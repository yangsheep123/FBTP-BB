from collections import deque

import numpy as np
import time
from typing import List, Tuple, Dict, Set
from dataclasses import dataclass
import heapq
import csv
import math
from scipy.special import gammainc, gamma
from scipy.optimize import minimize
import cvxpy as cp
from scipy.stats import norm
import numpy as np
from collections import deque, defaultdict
from typing import Set, Dict, Tuple, List

# 导入single_IBBR模块
import single_IBBR as ibbr

# 数据类定义
@dataclass
class Packet:
    """数据包类"""
    id: int
    size: int  # 包大小（bits）
    priority: int  # 优先级（1-5，1最高）
    timestamp: float  # 创建时间戳

@dataclass
class PacketSet:
    """发送包集合类"""
    sender_id: int
    receiver_id: int
    packets: List[Packet]
    total_size: int  # 总大小（bits）

@dataclass
class RouteResult:
    """路由结果类"""
    path: List[int]  # 路由路径
    total_edt: float  # 总EDT
    hop_count: int  # 跳数
    success_rate: float  # 成功率
    packet_delivery_rate: float  # 包传递率

class NetworkIBBR:
    """网络级IBBR算法类 - 直接使用single-IBBR.py中的函数"""
    
    def __init__(self, vehicles: List[ibbr.Point], alpha=1e-07, 
                 rate: float = 60000000, lambda_param: float = 0.5):
        """
        初始化网络IBBR算法
        
        参数:
            vehicles: 车辆列表（Point对象）
            alpha: 混合参数
            rate: 传输速率
            lambda_param: 常数λ
        """
        self.vehicles = vehicles
        self.alpha = alpha
        self.rate = rate
        self.lambda_param = lambda_param
        # 全局记录每个包的最优跳数 {包编号: 最优跳数}
        self.global_packet_hops = {}
        # 全局记录所有找到的路径，用于去重
        self.global_all_paths = []
        # 记录本次仿真的成功唯一路径
        self.successful_paths: List[List[int]] = []
        self._successful_path_set: Set[Tuple[int, ...]] = set()
        # 缓存每个节点的中继选择结果 {(节点ID, k): (中继列表, 目标函数值)}
        self.relay_selection_cache: Dict[Tuple[int, int], Tuple[List[int], float]] = {}
        # 缓存中继优先级 {(sender_id, relay_id): priority}
        self.priority_cache: Dict[Tuple[int, int], float] = {}
        # 缓存中继集合优先级 {(sender_id, relay_tuple): (best_relay_id, best_priority)}
        self.relay_set_priority_cache: Dict[Tuple[int, Tuple[int, ...]], Tuple[int, float]] = {}
        # 累计EDT总和
        self.total_edt: float = 0.0
        # 统计每个节点的传输次数 {节点ID: 传输次数}
        self.node_transmission_count: Dict[int, int] = {}
        # 统计每个中继节点接收到的包数量 {节点ID: 接收包数量}
        self.relay_packet_received_count: Dict[int, int] = {}


    def _simulate_broadcast_with_retries(self, sender_id: int, recv_ids: List[int], retries: int = 2) -> List[bool]:
        got = [False] * len(recv_ids)
        for _ in range(retries):
            mask = self._simulate_broadcast_once(sender_id, recv_ids)
            got = [a or b for a, b in zip(got, mask)]
        return got
        

    def _build_rho_for_sender(self, sender_id: int, recv_ids: List[int]) -> np.ndarray:
        """
        基于 single_IBBR 的 build_neighbor_correlation_matrix，
        生成与 recv_ids 顺序一致的相关性矩阵 (邻居间相关系数)。
        """
        if len(recv_ids) <= 1:
            # 单接收者时无相关性，返回 [1] 或 2x2 单位阵
            return np.eye(len(recv_ids), dtype=float)

        # 直接利用你已有的相关性构造函数（会按 recv_ids 的顺序返回矩阵）
        rho = ibbr.build_neighbor_correlation_matrix(sender_id, recv_ids, self.vehicles)

        # 数值安全处理：把矩阵投到"最接近的"对称且可分解（近似 PSD）
        rho = 0.5 * (rho + rho.T)
        # 将对角强制为 1（相关矩阵的必要条件）
        np.fill_diagonal(rho, 1.0)

        # 轻微收缩，避免奇异/非PSD带来的采样失败
        eps = 1e-6
        try:
            # 测试一次Cholesky；失败则进入 except 做收缩
            np.linalg.cholesky(rho + eps * np.eye(rho.shape[0]))
        except np.linalg.LinAlgError:
            # 简单收缩到单位阵：rho <- (1 - δ) * rho + δ * I
            delta = 0.05
            rho = (1.0 - delta) * rho + delta * np.eye(rho.shape[0])
            np.fill_diagonal(rho, 1.0)

        return rho


    def _sample_correlated_uniforms(self, rho: np.ndarray) -> np.ndarray:
        """
        用高斯 Copula 依据相关矩阵 rho 采样一组相关的 U(0,1) 随机数。
        """
        d = rho.shape[0]
        # 为稳健性再加一点极小抖动
        jitter = 1e-6
        cov = rho + jitter * np.eye(d)
        # 采样 d 维高斯，均值 0，协方差 cov
        x = np.random.multivariate_normal(mean=np.zeros(d), cov=cov)
        # 高斯CDF映射到(0,1)
        u = norm.cdf(x)
        return u


    def _simulate_broadcast_once(self, sender_id: int, recv_ids: List[int], harsh_factor: float = 3.5) -> List[bool]:
        """
        模拟"单次广播"：sender_id 同时向 recv_ids 广播一帧，
        返回每个接收者是否成功收到（布尔列表），并体现接收事件之间的相关性。
        
        参数:
            harsh_factor: 苛刻因子 (0-1)，越小越苛刻，默认0.3
        """
        if not recv_ids:
            return []

        # 逐个计算单链路成功概率 p_sj
        p_vec = []
        sv = self.vehicles[sender_id]
        for rid in recv_ids:
            rv = self.vehicles[rid]
            p_vec.append(ibbr.compute_pij_adaptive(sv, rv))
        p_arr = np.array(p_vec, dtype=float)
        
        # 应用苛刻因子，降低成功概率
        # p_arr = p_arr * harsh_factor

        # 获取与 recv_ids 顺序一致的相关矩阵 rho
        rho = self._build_rho_for_sender(sender_id, recv_ids)

        # 采样相关均匀随机数
        u = self._sample_correlated_uniforms(rho)
        u=u*harsh_factor

        # 判定每个接收者是否收到
        success_mask = (u <= p_arr)
        return success_mask.tolist()
      
    def _can_direct_communicate(self, from_id: int, to_id: int) -> bool:
        """检查两个车辆是否可以直接通信"""
        try:
            # 获取发送者的有效邻居节点
            neighbor_result = ibbr.get_useful_neighbors_3d(from_id, self.vehicles, return_indices=True)
            if not neighbor_result or not neighbor_result[0]:
                return False
            
            # 检查接收方是否在有效邻居中
            return to_id in neighbor_result[0]
            
        except Exception as e:
            print(f"检查直接通信时出错: {e}")
            return False
    

    def calculate_edt_with_beta(self, sender_id: int, beta: np.ndarray) -> float:
        """
        依据给定的全局 β 向量计算 EDT：
          EDT = a_full^T · β - 1/2 · β^T · W_full · β
        其中 a 与 W 通过 single_IBBR 的 compute_a_y_vectors 与 compute_W_matrix 构造，
        仅在 β 非零的车辆索引子集上计算后再映射回全局尺寸。

        参数:
            sender_id: 发送者车辆索引 i
            beta:      全局长度的 0/1 或实值权重向量，长度需等于车辆总数
        返回:
            EDT 标量
        """
        # 使用 i 的邻居作为 neighbor_indices（与 single_IBBR 约定一致）
        neighbor_indices, _ = ibbr.get_useful_neighbors_3d(sender_id, self.vehicles, return_indices=True)
        neighbor_indices = list(neighbor_indices)
        if not neighbor_indices:
            return 0.0
        # β 必须与邻居顺序一一对应
        if beta is None or len(beta) != len(neighbor_indices):
            return 0.0

        # 在邻居集合上计算 p、ρ、a、W
        vi = self.vehicles[sender_id]
        p_vec = np.array([ibbr.compute_pij_adaptive(vi, self.vehicles[j]) for j in neighbor_indices], dtype=float)
        rho = ibbr.build_neighbor_correlation_matrix(sender_id, neighbor_indices, self.vehicles)
        a, _y = ibbr.compute_a_y_vectors(sender_id, neighbor_indices, self.vehicles, self.rate)
        W = ibbr.compute_W_matrix(sender_id, p_vec, rho, self.rate)

        # 直接在邻居子空间计算 EDT
        edt = float(np.dot(a, beta) - 0.5 * float(beta.T @ (W @ beta)))
        return edt

    def calculate_edt_for_relays(self, sender_id: int, relays: List[int]) -> float:
        """
        便捷接口：按中继ID集合计算EDT（无需显式传入β）。
        β 按 sender 的邻居顺序构造，所选中继置 1，其余置 0。
        """
        neighbor_indices, _ = ibbr.get_useful_neighbors_3d(sender_id, self.vehicles, return_indices=True)
        neighbor_indices = list(neighbor_indices)
        if not neighbor_indices:
            return 0.0
        beta = np.zeros(len(neighbor_indices), dtype=float)
        pos_map = {nid: idx for idx, nid in enumerate(neighbor_indices)}
        for r in relays:
            if r in pos_map:
                beta[pos_map[r]] = 1.0
        return self.calculate_edt_with_beta(sender_id, beta)

    def calculate_etx(self) -> float:
        """
        计算ETX (Expected Transmission Count)
        
        ETX = 总传输次数 / 成功接收的唯一包数量
        
        其中：
        - 总传输次数：所有节点（不包括起始节点）在广播中发送的包数量（包含重复）
        - 成功接收的唯一包数量：接收方最终收到的不同包的数量（使用global_packet_hops统计）
        
        返回:
            float: ETX值，如果分母为0则返回0
        """
        # 计算总传输次数（所有节点的传输次数之和）
        total_transmissions = sum(self.node_transmission_count.values())
        
        # 计算成功接收的唯一包数量（使用global_packet_hops，表示实际到达接收节点的包）
        unique_packets_received = len(self.global_packet_hops)
        
        # 计算ETX
        if unique_packets_received > 0:
            etx = total_transmissions / unique_packets_received
        else:
            etx = 0.0
        
        print(f"\n=== ETX计算详情 ===")
        print(f"节点传输次数统计:")
        for node_id, count in sorted(self.node_transmission_count.items()):
            print(f"  节点{node_id}: {count}次传输")
        print(f"总传输次数: {total_transmissions}")
        print(f"成功接收的唯一包数量: {unique_packets_received}")
        print(f"ETX = {total_transmissions} / {unique_packets_received} = {etx:.4f}")
        
        return etx

    def calculate_throughput(self) -> float:
        """
        计算Throughput（吞吐量）
        
        Throughput = 所有中继节点接收到的包数量累加（不包括最终接收节点收到的包）
        
        返回:
            float: Throughput值
        """
        # 计算所有中继节点接收到的包数量总和
        total_relay_packets = sum(self.relay_packet_received_count.values())
        
        print(f"\n=== Throughput计算详情 ===")
        print(f"中继节点接收包数量统计:")
        for node_id, count in sorted(self.relay_packet_received_count.items()):
            print(f"  中继节点{node_id}: {count}个包")
        print(f"总中继接收包数量: {total_relay_packets}")
        print(f"Throughput = {total_relay_packets}")
        
        return float(total_relay_packets)


    def _get_redundancy_penalty_from_single_ibbr(self, sender_id: int, relay_set: List[int]) -> float:
            """
            计算结构冗余惩罚函数 Φ(Ωᵢ)
            
            公式：Φ(Ωᵢ) = 1 - Σ_{jk≠jl, jk,jl∈Ωᵢ} (w_jk,jl / Σ_{m≠n, m,n∈Ωᵢ} w_m,n) ⋅ ρ_jk,jl
            其中：w_jk,jl = p_ijk ⋅ p_ijl
            """
            if len(relay_set) <= 1:
                return 1.0  # 单个中继无冗余
            
            try:
                # 获取发送者的邻居索引
                all_nbr_idx, _ = ibbr.get_useful_neighbors_3d(sender_id, self.vehicles, return_indices=True)
                
                # 找到中继集合在邻居中的索引
                relay_indices_in_neighbors = []
                for relay_id in relay_set:
                    if relay_id in all_nbr_idx:
                        relay_indices_in_neighbors.append(all_nbr_idx.index(relay_id))
                
                if len(relay_indices_in_neighbors) < 2:
                    return 1.0
                
                # 使用DA.py中已有的相关性矩阵
                rho = ibbr.build_neighbor_correlation_matrix(sender_id, all_nbr_idx, self.vehicles)
                
                # 计算每个中继节点的通信概率 p_ijk
                sender_vehicle = self.vehicles[sender_id]
                p_ij_list = []
                for relay_id in relay_set:
                    relay_vehicle = self.vehicles[relay_id]
                    p_ij = ibbr.compute_pij_adaptive(sender_vehicle, relay_vehicle)
                    p_ij_list.append(p_ij)
                
                # 计算 w_jk,jl = p_ijk ⋅ p_ijl 和总和
                total_w_sum = 0.0
                w_matrix = {}
                
                for i, jk_idx in enumerate(relay_indices_in_neighbors):
                    for j, jl_idx in enumerate(relay_indices_in_neighbors):
                        if i != j:  # jk ≠ jl
                            w_jk_jl = p_ij_list[i] * p_ij_list[j]
                            w_matrix[(jk_idx, jl_idx)] = w_jk_jl
                            total_w_sum += w_jk_jl
                
                if total_w_sum <= 0:
                    return 1.0
                
                # 计算 Φ(Ωᵢ) = 1 - Σ (w_jk,jl / Σ w_m,n) ⋅ ρ_jk,jl
                phi_sum = 0.0
                
                for i, jk_idx in enumerate(relay_indices_in_neighbors):
                    for j, jl_idx in enumerate(relay_indices_in_neighbors):
                        if i != j:  # jk ≠ jl
                            w_jk_jl = w_matrix[(jk_idx, jl_idx)]
                            rho_jk_jl = rho[jk_idx, jl_idx]
                            
                            # 计算 (w_jk,jl / Σ w_m,n) ⋅ ρ_jk,jl
                            term = (w_jk_jl / total_w_sum) * rho_jk_jl
                            phi_sum += term
                
                phi_omega = 1.0 - phi_sum
                
                # # 确保结果在合理范围内
                # phi_omega = max(0.1, min(1.0, phi_omega))
                
                return phi_omega
                
            except Exception as e:
                print(f"获取冗余惩罚时出错: {e}")
                return 1.0  # 出错时返回无惩罚
        
      
    def _calculate_packet_delivery_rate(
            self,
            path: List[int],
            packet_set: PacketSet,
            k: int = None,
            max_hops: int = 80,
    ) -> float:
        """
        在真实传输中计算包投递率（启用"相关广播 + 重复 + 去重转发"的仿真）。
        注意：这里不再按给定 path 逐跳判定，而是取 path[0] 和 path[-1] 作为 (sender, receiver)，
        用广播树仿真让重复自然发生，更贴近机会路由。
        """
        # 兜底：空路径或只有一个节点
        if not path or len(path) <= 1:
            return 1.0

        sender_id = path[0]
        receiver_id = path[-1]

        # # 若未显式传入，给出稳妥默认值（也可以在 __init__ 里统一设置 self.default_k 等）
        # if k is None:
        #     k = getattr(self, "default_k", 5)
        # if max_hops is None:
        #     max_hops = getattr(self, "default_max_hops", 80)

        total_sent_packets = len(packet_set.packets)
        print(f"\n=== 开始模拟网络传播过程（含重复与相关） ===")
        print(f"发送包数量: {total_sent_packets}")
        print(f"包编号范围: 0-{total_sent_packets - 1}")
        print(f"端点: {sender_id} -> {receiver_id}（忽略中间 path，使用广播树仿真）")
        print(f"仿真参数: k={k}, max_hops={max_hops}")

        # —— 核心改动：用"重复广播树"仿真（会产生同跳多中继同时收到的重复） ——
        pdr, avg_hops, eff_fwd, total_events, total_dups = self.simulate_delivery_with_duplicates(
            sender_id=sender_id,
            receiver_id=receiver_id,
            packet_set=packet_set,
            k=k,
            max_hops=max_hops
        )

        # 输出统计
        print(f"\n=== 网络传播模拟结果（含重复与相关） ===")
        print(f"端点: {sender_id}->{receiver_id}")
        print(f"发送包数量: {total_sent_packets}")
        print(f"包投递率 PDR: {pdr:.4f} ({pdr * 100:.2f}%)")
        print(f"成功包平均跳数: {avg_hops:.2f}")
        print(f"平均每流广播事件: {eff_fwd:.2f}")
        print(f"总广播事件: {total_events}, 累计重复接收: {total_dups}")

        # 说明：simulate_delivery_with_duplicates 内部已维护 self.global_packet_hops
        # 用于别处统计"最优跳数"等。这里就直接返回 PDR。
        return pdr

    # 获取中继节点之间的相关性 rho 值
    def _get_relay_correlation(self, sender_id: int, relays: List[int]) -> Dict[Tuple[int, int], float]:
        
        if len(relays) < 2:
            return {}
        
        # 获取发送者的邻居索引（全局过滤已在 single_IBBR 中统一处理）
        all_nbr_idx, _ = ibbr.get_useful_neighbors_3d(sender_id, self.vehicles, return_indices=True)
        
        # 找到中继集合在邻居中的索引
        relay_indices = [all_nbr_idx.index(relay_id) for relay_id in relays if relay_id in all_nbr_idx]
        
        # 构建相关性矩阵（带目标过滤）
        rho_matrix = ibbr.build_neighbor_correlation_matrix(sender_id, all_nbr_idx, self.vehicles)
        
        # 转换为字典形式便于查询
        rho_dict = {}
        for i, relay1 in enumerate(relays):
            for j, relay2 in enumerate(relays):
                if i < j and i < len(relay_indices) and j < len(relay_indices):
                    rho = rho_matrix[relay_indices[i], relay_indices[j]]
                    rho_dict[(relay1, relay2)] = rho
                    rho_dict[(relay2, relay1)] = rho  # 对称性
        
        return rho_dict


    def _simulate_packet_broadcast_tree(
            self,
            packet: Packet,
            sender_id: int,
            target_id: int,
            packet_set: PacketSet,
            k: int,
            max_hops: int = 80
    ) -> Tuple[bool, int, int, int]:
        """
        用"相关广播 + 优先级机制"仿真一份包在网络中的传播：
          - 每一跳：发送者 -> 选出的 k 个中继（不筛掉任何人）
          - 用高斯 Copula 一次性判定哪些中继成功接收（会有多个）=> 产生重复
          - 优先级机制：如果多个中继同时收到包，只选择优先级最高的一个继续传输
          - 优先级计算：score = λ*y + (1-λ)*EDT
          - 每个节点同一包只首次转发一次（去环/抑爆）
        返回:
          delivered: 是否到达目标
          hops_to_dst: 若成功，首次到达的跳数，否则 0
          tx_events: 发生了多少次"广播事件"（每个事件=某节点向它的k个中继广播一次）
          dup_receives: 在所有事件中累计的"重复接收数"（每事件 max(0, 成功数-1) 之和）
        """
        print(f"    包{packet.id}: 开始广播树仿真，从{sender_id}到{target_id}")
        
        # BFS 队列：元素 (node, hop, path)
        q = deque([(sender_id, 0, [sender_id])])
        # 使用"路径级"去重：允许同一节点在不同路径下多次转发
        seen_paths: Set[Tuple[int, ...]] = {(sender_id,)}
        # 父指针：记录首次到达每个节点的前驱，用于还原路径
        parent: Dict[int, int] = {}

        tx_events = 0
        dup_receives = 0

        while q:
            u, hop, path = q.popleft()
            if hop >= max_hops:
                continue

            # 检查当前节点是否可以直接到达目标
            if self._can_direct_communicate(u, target_id):
                # 计算直接通信概率
                u_vehicle = self.vehicles[u]
                target_vehicle = self.vehicles[target_id]
                direct_prob = ibbr.compute_pij_adaptive(u_vehicle, target_vehicle)
                distance = np.sqrt((u_vehicle.x - target_vehicle.x)**2 + 
                                 (u_vehicle.y - target_vehicle.y)**2 + 
                                 (u_vehicle.z - target_vehicle.z)**2)
                
                print(f"      DEBUG: 车辆{u}可以直接到达目标{target_id}")
                print(f"      DEBUG: 直接通信概率: {direct_prob:.6f}, 距离: {distance:.1f}m")
                
                # 直接向目标广播
                mask = self._simulate_broadcast_once(u, [target_id])
                # 统计节点传输次数（直接传输到目标的情况）
                if u != sender_id:  # 排除起始节点的初始发送
                    self.node_transmission_count[u] = self.node_transmission_count.get(u, 0) + 1
                
                if mask[0]:  # 如果成功到达目标
                    print(f"      DEBUG: 车辆{u}直接广播成功到达目标{target_id}")
                    # 记录父指针
                    if target_id not in parent:
                        parent[target_id] = u
                    # 还原路径 sender -> ... -> target
                    path_nodes: List[int] = [target_id]
                    cur = target_id
                    while cur in parent:
                        cur = parent[cur]
                        path_nodes.append(cur)
                    if path_nodes[-1] != sender_id:
                        path_nodes.append(sender_id)
                    path_nodes.reverse()
                    # 去重记录成功路径
                    t = tuple(path_nodes)
                    if t not in self._successful_path_set:
                        self._successful_path_set.add(t)
                        self.successful_paths.append(path_nodes)
                        print(f"      DEBUG: 记录新的成功路径: {path_nodes}")
                        # 直接计算这条路径的EDT并累加
                        path_edt = self.calculate_edt_for_relays(path_nodes[0], path_nodes[1:-1])
                        self.total_edt += path_edt
                        print(f"      DEBUG: 路径EDT: {path_edt:.6f}, 累计EDT: {self.total_edt:.6f}")
                    # 更新最小跳数
                    current_hops = hop + 1
                    if packet.id not in self.global_packet_hops:
                        self.global_packet_hops[packet.id] = current_hops
                        print(f"      DEBUG: 包{packet.id}首次到达目标，跳数: {current_hops}")
                    elif current_hops < self.global_packet_hops[packet.id]:
                        self.global_packet_hops[packet.id] = current_hops
                        print(f"      DEBUG: 包{packet.id}发现更短路径，更新跳数: {current_hops}")
                    # 继续传播，不立即终止
                    print(f"      DEBUG: 包{packet.id}直接到达目标，继续传播寻找更多路径")
                else:
                    print(f"      DEBUG: 车辆{u}直接广播失败，继续传播")
                    # 直接广播失败，但继续传播寻找其他路径
                    # 不返回，继续执行后续的中继选择逻辑

            # 邻居（可用）与 IBBR 选 k 个"候选中继"
            nbr_res = ibbr.get_useful_neighbors_3d(u, self.vehicles, return_indices=True)
            if not nbr_res or not nbr_res[0]:
                continue
            neighbors = nbr_res[0]
            
            # 检查目标是否在邻居中，如果是则直接传输
            if target_id in neighbors:
                print(f"      DEBUG: 目标{target_id}在车辆{u}的邻居中，直接传输")
                # 直接向目标广播
                mask = self._simulate_broadcast_once(u, [target_id])
                # 统计节点传输次数（直接传输到目标的情况）
                if u != sender_id:  # 排除起始节点的初始发送
                    self.node_transmission_count[u] = self.node_transmission_count.get(u, 0) + 1
                
                if mask[0]:  # 如果成功到达目标
                    print(f"      DEBUG: 车辆{u}直接传输成功到达目标{target_id}")
                    # 记录父指针
                    if target_id not in parent:
                        parent[target_id] = u
                    # 还原路径 sender -> ... -> target
                    path_nodes: List[int] = [target_id]
                    cur = target_id
                    while cur in parent:
                        cur = parent[cur]
                        path_nodes.append(cur)
                    if path_nodes[-1] != sender_id:
                        path_nodes.append(sender_id)
                    path_nodes.reverse()
                    # 去重记录成功路径
                    t = tuple(path_nodes)
                    if t not in self._successful_path_set:
                        self._successful_path_set.add(t)
                        self.successful_paths.append(path_nodes)
                        print(f"      DEBUG: 记录新的成功路径: {path_nodes}")
                        # 直接计算这条路径的EDT并累加
                        path_edt = self.calculate_edt_for_relays(path_nodes[0], path_nodes[1:-1])
                        self.total_edt += path_edt
                        print(f"      DEBUG: 路径EDT: {path_edt:.6f}, 累计EDT: {self.total_edt:.6f}")
                    # 更新最小跳数
                    current_hops = hop + 1
                    if packet.id not in self.global_packet_hops:
                        self.global_packet_hops[packet.id] = current_hops
                        print(f"      DEBUG: 包{packet.id}首次到达目标，跳数: {current_hops}")
                    elif current_hops < self.global_packet_hops[packet.id]:
                        self.global_packet_hops[packet.id] = current_hops
                        print(f"      DEBUG: 包{packet.id}发现更短路径，更新跳数: {current_hops}")
                    # 继续传播，不立即终止
                    print(f"      DEBUG: 包{packet.id}直接到达目标，继续传播寻找更多路径")
                else:
                    print(f"      DEBUG: 车辆{u}直接传输失败")
                # 无论成功失败，都继续传播（因为目标在邻居中，不需要寻找中继）
                continue

            selected_relays, _ = self._ibbr_select_from_neighbors(u, neighbors, k)

            if not selected_relays:
                continue
                

            # —— 关键：对本跳 k 个中继做"一次性相关广播判定"，产生重复 ——
            mask = self._simulate_broadcast_once(u, selected_relays)  # 不做筛选，只决定谁成功
            receivers = [r for r, ok in zip(selected_relays, mask) if ok]
            
            print(f"      车辆{u}向中继{selected_relays}广播，成功接收: {receivers}")

            tx_events += 1
            # 统计节点传输次数（不包括起始阶段发送的packet_count个包）
            if u != sender_id:  # 排除起始节点的初始发送
                self.node_transmission_count[u] = self.node_transmission_count.get(u, 0) + 1
            
            if len(receivers) > 1:
                dup_receives += (len(receivers) - 1)
                print(f"      DEBUG: 多个中继同时收到包，应用优先级机制")

            # 应用优先级机制：如果有多个接收者，只选择优先级最高的一个继续传输
            if len(receivers) > 1:
                # 选择优先级最高的中继
                highest_priority_relay = self._select_highest_priority_relay(receivers, u, packet_set)
                if highest_priority_relay is not None:
                    receivers = [highest_priority_relay]  # 只保留优先级最高的中继
                    print(f"      DEBUG: 优先级机制生效，只保留中继{highest_priority_relay}继续传输")
                else:
                    print(f"      DEBUG: 优先级选择失败，跳过所有接收者")
                    continue
            elif len(receivers) == 1:
                print(f"      DEBUG: 只有一个中继收到包，无需优先级选择")

            # 在优先级机制选择出唯一中继后，统计中继节点接收到的包数量（不包括最终接收节点）
            for receiver_id in receivers:
                if receiver_id != target_id:  # 只统计中继节点，不包括最终接收节点
                    self.relay_packet_received_count[receiver_id] = self.relay_packet_received_count.get(receiver_id, 0) + 1

            # 处理接收者（现在receivers中最多只有一个中继）
            for v in receivers:
                if v == target_id:
                    # 记录父指针
                    if v not in parent:
                        parent[v] = u
                    # 还原路径 sender -> ... -> target
                    path_nodes: List[int] = [v]
                    cur = v
                    while cur in parent:
                        cur = parent[cur]
                        path_nodes.append(cur)
                    if path_nodes[-1] != sender_id:
                        path_nodes.append(sender_id)
                    path_nodes.reverse()
                    # 去重记录成功路径
                    t = tuple(path_nodes)
                    if t not in self._successful_path_set:
                        self._successful_path_set.add(t)
                        self.successful_paths.append(path_nodes)
                        print(f"      DEBUG: 记录新的成功路径: {path_nodes}")
                        # 直接计算这条路径的EDT并累加
                        path_edt = self.calculate_edt_for_relays(path_nodes[0], path_nodes[1:-1])
                        self.total_edt += path_edt
                        print(f"      DEBUG: 路径EDT: {path_edt:.6f}, 累计EDT: {self.total_edt:.6f}")
                    # 更新最小跳数（记录首次到达的跳数）
                    current_hops = hop + 1
                    if packet.id not in self.global_packet_hops:
                        self.global_packet_hops[packet.id] = current_hops
                        print(f"      DEBUG: 包{packet.id}首次到达目标，跳数: {current_hops}")
                    elif current_hops < self.global_packet_hops[packet.id]:
                        self.global_packet_hops[packet.id] = current_hops
                        print(f"      DEBUG: 包{packet.id}发现更短路径，更新跳数: {current_hops}")
                    # 继续传播，不立即终止
                    print(f"      DEBUG: 包{packet.id}到达目标，继续传播寻找更多路径")
                # 检查路径是否已经访问过（防止重复路径）
                new_path = tuple(path + [v])
                if new_path not in seen_paths:
                    # 记录父指针（首次）
                    if v not in parent:
                        parent[v] = u
                    seen_paths.add(new_path)
                    q.append((v, hop + 1, path + [v]))

        print(f"    包{packet.id}: 广播树仿真结束")
        # 检查是否有成功路径
        if packet.id in self.global_packet_hops:
            min_hops = self.global_packet_hops[packet.id]
            print(f"    包{packet.id}: 仿真完成，最小跳数: {min_hops}")
            return True, min_hops, tx_events, dup_receives
        else:
            print(f"    包{packet.id}: 仿真完成，未到达目标")
            return False, 0, tx_events, dup_receives

    def simulate_delivery_with_duplicates(
            self,
            sender_id: int,
            receiver_id: int,
            packet_set: PacketSet,
            k: int,
            max_hops: int = 80,
            retries: int = 2
    ) -> Tuple[float, float, float, int, int]:
        """
        对 packet_set 中每个包执行"相关广播 + 去重转发"的仿真。
        返回：
          PDR, AvgHops(只对成功包), EffForwardings_per_flow(平均广播事件数),
          TotalTxEvents(总广播事件数), TotalDupReceives(总重复接收数)
        同时更新 self.global_packet_hops[packet_id] 为首次到达的最小跳数。
        """
        # 重置成功路径收集容器
        self.successful_paths = []
        self._successful_path_set = set()
        # 清空中继选择缓存，确保每次仿真使用新的缓存
        self.relay_selection_cache.clear()
        # 清空优先级缓存，确保每次仿真使用新的缓存
        self.priority_cache.clear()
        self.relay_set_priority_cache.clear()
        # 重置累计EDT
        self.total_edt = 0.0
        # 重置传输次数统计
        self.node_transmission_count.clear()
        # 重置中继节点接收包数量统计
        self.relay_packet_received_count.clear()

        total = len(packet_set.packets)
        delivered = 0
        hop_sum = 0
        total_events = 0
        total_dups = 0

        for pkt in packet_set.packets:
            print(f"\n=== 开始传输包 {pkt.id} ===")
            attempt = 0
            pkt_success = False
            best_hops = None
            while attempt <= retries:
                if attempt > 0:
                    print(f"--- 重传尝试 {attempt}/{retries}：包{pkt.id} ---")
                ok, hops, ev, dups = self._simulate_packet_broadcast_tree(
                    pkt, sender_id, receiver_id, packet_set, k, max_hops
                )
                total_events += ev
                total_dups += dups
                if ok:
                    pkt_success = True
                    best_hops = hops if best_hops is None else min(best_hops, hops)
                    break
                attempt += 1

            if pkt_success:
                delivered += 1
                hop_sum += (best_hops if best_hops is not None else 0)
                # 记录/更新最优跳数
                if (pkt.id not in self.global_packet_hops) or ((best_hops is not None) and (best_hops < self.global_packet_hops[pkt.id])):
                    self.global_packet_hops[pkt.id] = best_hops if best_hops is not None else 0
                # 显示前几个成功包的信息
                if delivered <= 5:
                    print(f"包{pkt.id}成功到达目标，跳数: {best_hops}")
                print(f"=== 包 {pkt.id} 传输完成：成功 ===")
            else:
                # 显示前几个失败包的信息
                if len(packet_set.packets) - delivered <= 5:
                    print(f"包{pkt.id}传输失败（含{retries}次重传）")
                print(f"=== 包 {pkt.id} 传输完成：失败 ===")

        pdr = delivered / total if total > 0 else 0.0
        avg_hops = (hop_sum / delivered) if delivered > 0 else 0.0
        eff_fwd = (total_events / total) if total > 0 else 0.0

        print("\n=== 重复广播仿真统计 ===")
        print(f"发送方: {sender_id} -> 接收方: {receiver_id}")
        print(f"包总数: {total}, 成功: {delivered}  (PDR={pdr:.4f})")
        print(f"成功包平均跳数: {avg_hops:.2f}")
        print(f"平均每流广播事件: {eff_fwd:.2f}")
        print(f"总广播事件: {total_events}, 累计重复接收: {total_dups}")
        
        # 显示缓存统计
        cache_hits = sum(1 for key in self.relay_selection_cache.keys() if key[0] == sender_id)
        priority_cache_hits = sum(1 for key in self.priority_cache.keys() if key[0] == sender_id)
        relay_set_cache_hits = sum(1 for key in self.relay_set_priority_cache.keys() if key[0] == sender_id)
        # print(f"发送方缓存命中次数: {cache_hits}")
        # print(f"优先级缓存命中次数: {priority_cache_hits}")
        # print(f"中继集合优先级缓存命中次数: {relay_set_cache_hits}")
        # print(f"总缓存条目数: {len(self.relay_selection_cache)}")
        # print(f"优先级缓存条目数: {len(self.priority_cache)}")
        # print(f"中继集合优先级缓存条目数: {len(self.relay_set_priority_cache)}")

        return pdr, avg_hops, eff_fwd, total_events, total_dups

    def _calculate_relay_priority(self, relay_id: int, sender_id: int, packet_set: PacketSet) -> float:
        """
        计算中继节点的优先级
        score = λ*y + (1-λ)*EDT
        
        参数:
            relay_id: 中继节点ID
            sender_id: 发送节点ID
            target_id: 目标节点ID
            packet_set: 数据包集合
            
        返回:
            float: 优先级分数
        """
        # 优先级缓存（避免重复计算）
        cache_key = (sender_id, relay_id)
        if cache_key in self.priority_cache:
            return self.priority_cache[cache_key]

        relay_vehicle = self.vehicles[relay_id]
        
        # 计算y坐标分量 (λ*y)
        y_component = relay_vehicle.y * self.lambda_param
        
        # 计算EDT分量 ((1-λ)*EDT)
        # 计算从sender到relay的EDT
        edt_component = self.calculate_edt_for_relays(sender_id, [relay_id]) * (1.0 - self.lambda_param)
        
        # 总优先级分数
        priority_score = y_component+edt_component
        
        # 写入缓存
        self.priority_cache[cache_key] = priority_score
        
        # print(f"      DEBUG: 中继{relay_id}优先级计算: y={relay_vehicle.y:.2f}, λ={self.lambda_param}, y分量={y_component:.4f}, EDT={edt_component:.4f}, 总分={priority_score:.4f}")
        
        return priority_score

    def _select_highest_priority_relay(self, receivers: List[int], sender_id: int, packet_set: PacketSet) -> int:
        """
        从成功接收包的中继中选择优先级最高的一个
        
        参数:
            receivers: 成功接收包的中继列表
            sender_id: 发送节点ID
            target_id: 目标节点ID
            packet_set: 数据包集合
            
        返回:
            int: 优先级最高的中继ID
        """
        if not receivers:
            return None
        
        if len(receivers) == 1:
            return receivers[0]

        # 中继集合优先级缓存（避免重复计算）
        receivers_tuple = tuple(sorted(receivers))  # 排序确保缓存键一致性
        cache_key = (sender_id, receivers_tuple)
        if cache_key in self.relay_set_priority_cache:
            best_relay_id, best_priority = self.relay_set_priority_cache[cache_key]
            print(f"      DEBUG: 使用缓存的中继集合优先级: {best_relay_id} (优先级={best_priority:.4f})")
            return best_relay_id
        
        # 计算每个中继的优先级
        relay_priorities = []
        for relay_id in receivers:
            priority = self._calculate_relay_priority(relay_id, sender_id, packet_set)
            relay_priorities.append((priority, relay_id))
        
        # 按优先级排序（降序）
        relay_priorities.sort(reverse=True)
        
        # 选择优先级最高的中继
        highest_priority_relay = relay_priorities[0][1]
        highest_priority_score = relay_priorities[0][0]
        
        # 缓存中继集合优先级结果
        self.relay_set_priority_cache[cache_key] = (highest_priority_relay, highest_priority_score)
        
        print(f"      DEBUG: 优先级选择 - 接收中继: {receivers}")
        for priority, relay_id in relay_priorities:
            print(f"      DEBUG:   中继{relay_id}: 优先级={priority:.4f}")
        print(f"      DEBUG: 选择优先级最高的中继: {highest_priority_relay} (优先级={highest_priority_score:.4f})")
        
        return highest_priority_relay

    def _ibbr_select_from_neighbors(self, current_id: int, neighbors: List[int], k: int) -> Tuple[List[int], float]:
        """
        从邻居节点中使用IBBR算法选择最优中继
        先过滤掉y坐标值大于接收节点的邻居节点
        使用缓存避免重复计算
        
        参数:
            current_id: 当前节点ID
            neighbors: 邻居节点列表
            k: 选择的中继数量
            
        返回:
            Tuple[List[int], float]: (选中的中继列表, 目标函数值)
        """
        # 检查缓存
        cache_key = (current_id, k)
        if cache_key in self.relay_selection_cache:
            cached_relays, cached_value = self.relay_selection_cache[cache_key]
            print(f"    使用缓存的中继选择结果: {cached_relays}")
            return cached_relays, cached_value
        
        if len(neighbors) <= k:
            # 邻居数量不超过k，全部选择
            result = (neighbors, 0.0)
            # 缓存结果
            self.relay_selection_cache[cache_key] = result
            return result
        
        print(f"    调用IBBR算法为车辆{current_id}选择{k}个最优中继...")
        
        try:
            # 使用IBBR_algorithm选择最优中继，传入过滤后的邻居节点
            optimal_relays, optimal_value = ibbr.IBBR_algorithm(
                current_id, self.vehicles, k, self.alpha, self.rate
            )
            
            if optimal_relays:
                print(f"    IBBR算法成功选择中继: {optimal_relays}")
                print(f"    目标函数值: {optimal_value:.6f}")
                result = (optimal_relays, optimal_value)
                # 缓存结果
                self.relay_selection_cache[cache_key] = result
                return result
            else:
                print(f"    IBBR算法未找到可行中继，使用邻居评分选择")
                return [], 0.0
                
        except Exception as e:
            print(f"    IBBR算法调用出错: {e}")
            return [], 0.0
    
    def _create_dummy_packet_set(self):
        """创建虚拟包集合用于计算路径指标"""
        packets = [Packet(id=0, size=1024, priority=1, timestamp=time.time())]
        return PacketSet(sender_id=0, receiver_id=0, packets=packets, total_size=1024)
    
    def _get_sender_id_from_path(self, path: List[int]) -> int:
        """从路径中获取发送者ID（路径的第一个节点）"""
        return path[0] if path else 0

    def calculate_edt_with_beta(self, sender_id: int, beta: np.ndarray) -> float:
        """
        依据给定的全局 β 向量计算 EDT：
          EDT = a_full^T · β - 1/2 · β^T · W_full · β
        其中 a 与 W 通过 single_IBBR 的 compute_a_y_vectors 与 compute_W_matrix 构造，
        仅在 β 非零的车辆索引子集上计算后再映射回全局尺寸。

        参数:
            sender_id: 发送者车辆索引 i
            beta:      全局长度的 0/1 或实值权重向量，长度需等于车辆总数
        返回:
            EDT 标量
        """
        # 使用 i 的邻居作为 neighbor_indices（全局过滤已在 single_IBBR 中统一处理）
        neighbor_indices, _ = ibbr.get_useful_neighbors_3d(sender_id, self.vehicles, return_indices=True)
        neighbor_indices = list(neighbor_indices)
        if not neighbor_indices:
            return 0.0
        # β 必须与邻居顺序一一对应
        if beta is None or len(beta) != len(neighbor_indices):
            return 0.0

        # 在邻居集合上计算 p、ρ、a、W
        vi = self.vehicles[sender_id]
        p_vec = np.array([ibbr.compute_pij_adaptive(vi, self.vehicles[j]) for j in neighbor_indices], dtype=float)
        rho = ibbr.build_neighbor_correlation_matrix(sender_id, neighbor_indices, self.vehicles)
        a, _y = ibbr.compute_a_y_vectors(sender_id, neighbor_indices, self.vehicles, self.rate)
        W = ibbr.compute_W_matrix(sender_id, p_vec, rho, self.rate)

        # 直接在邻居子空间计算 EDT
        edt = float(np.dot(a, beta) - 0.5 * float(beta.T @ (W @ beta)))
        return edt

    def calculate_edt_for_relays(self, sender_id: int, relays: List[int]) -> float:
        """
        便捷接口：按中继ID集合计算EDT（无需显式传入β）。
        β 按 sender 的邻居顺序构造，所选中继置 1，其余置 0。
        """
        neighbor_indices, _ = ibbr.get_useful_neighbors_3d(sender_id, self.vehicles, return_indices=True)
        neighbor_indices = list(neighbor_indices)
        if not neighbor_indices:
            return 0.0
        beta = np.zeros(len(neighbor_indices), dtype=float)
        pos_map = {nid: idx for idx, nid in enumerate(neighbor_indices)}
        for r in relays:
            if r in pos_map:
                beta[pos_map[r]] = 1.0
        return self.calculate_edt_with_beta(sender_id, beta)

def create_sample_packet_set(sender_id: int, receiver_id: int, 
                           packet_count: int = 10, packet_size: int = 1024) -> PacketSet:
    """创建示例包集合"""
    packets = []
    total_size = 0
    
    for i in range(packet_count):
        packet = Packet(
            id=i,
            size=packet_size,
            priority=np.random.randint(1, 6),
            timestamp=time.time() + i
        )
        packets.append(packet)
        total_size += packet_size
    
    return PacketSet(sender_id, receiver_id, packets, total_size)

# def main():
#     """主函数 - 计算EDT、投递率和最佳平均跳数"""
#     print("=== 网络级IBBR算法测试 ===")
#
#     # 直接使用single-IBBR.py中已加载的车辆数据
#     if not ibbr.vehicles:
#         print("无法获取车辆数据，程序退出")
#         return
#
#     print(f"成功获取 {len(ibbr.vehicles)} 个车辆")
#
#     # 创建网络IBBR实例
#     network_ibbr = NetworkIBBR(ibbr.vehicles, alpha=0.9, rate=60000000, lambda_param=0.5)
#
#     # 测试参数
#     sender_id = 0
#     receiver_id = 306
#     packet_count = 1000
#     packet_size = 2048
#     k = 5
#     max_hops = 80
#
#     # 创建包集合
#     packet_set = create_sample_packet_set(sender_id, receiver_id, packet_count, packet_size)
#
#     print(f"\n发送车辆: {sender_id} -> 接收车辆: {receiver_id}")
#     print(f"包数量: {packet_count}, 每跳中继数: {k}")
#
#     # 设置全局目标ID，启用统一邻居过滤
#     ibbr.set_global_target_id(receiver_id)
#
#     # 执行广播树仿真
#     start_time = time.time()
#     pdr, avg_hops, _, _, _ = network_ibbr.simulate_delivery_with_duplicates(
#         sender_id=sender_id,
#         receiver_id=receiver_id,
#         packet_set=packet_set,
#         k=k,
#         max_hops=max_hops
#     )
#
#     # 计算投递率：收到的不重复包个数 / 数据包总数
#     total_sent_packets = len(packet_set.packets)
#     if network_ibbr.global_packet_hops:
#         successful_count = len(network_ibbr.global_packet_hops)  # 收到的不重复包个数
#         delivery_rate = successful_count / total_sent_packets
#     else:
#         successful_count = 0
#         delivery_rate = 0.0
#
#     # 基于广播树仿真记录的真实成功路径计算EDT
#     print(f"\n=== 基于仿真成功路径计算EDT ===")
#     successful_paths = network_ibbr.successful_paths
#
#     # 直接使用累计的EDT
#     total_edt = network_ibbr.total_edt
#     if successful_paths:
#         print(f"成功路径数: {len(successful_paths)}")
#         print(f"累计EDT: {total_edt:.6f}")
#     else:
#         # 如果没有成功路径，使用直接路径计算EDT
#         direct_path = [sender_id, receiver_id]
#         total_edt = network_ibbr.calculate_edt_for_relays(direct_path[0], direct_path[1:-1])
#         print(f"无成功路径，使用直接路径计算EDT")
#
#     execution_time = time.time() - start_time
#     # 计算并输出ETX
#     etx = network_ibbr.calculate_etx()
#
#     # 输出三个核心指标
#     print(f"\n=== 我们的核心指标结果 ===")
#     print(f"\n发送车辆: {sender_id} -> 接收车辆: {receiver_id}，距离：{ibbr.vehicles[receiver_id].y-ibbr.vehicles[sender_id].y},z值：{ibbr.vehicles[receiver_id].z}")
#     print(f"包数量: {packet_count}, 每跳中继数: {k}")
#     print(f"执行时间: {execution_time:.4f} 秒")
#     print(f"ETX: {etx:.4f}")
#     # print(f"EDT: {total_edt:.6f}")
#     print(f"投递率: {delivery_rate:.4f} ({delivery_rate*100:.2f}%)")
#     print(f"最佳平均跳数: {avg_hops:.2f}")
#
#
#
#
#     # 显示成功传输的包数量
#     print(f"成功传输包数: {successful_count}/{total_sent_packets}")
#     print(f"成功路径数: {len(successful_paths) if successful_paths else 0}")
#
#     # 打印所有成功的路径
#     print(f"\n=== 成功路径详情 ===")
#     if successful_paths:
#         print(f"找到 {len(successful_paths)} 条成功路径:")
#         for i, path in enumerate(successful_paths):
#             # path_edt = network_ibbr.calculate_edt_for_relays(path[0], path[1:-1])
#             path_hops = len(path) - 1
#             print(f"  路径{i+1}: {path}")
#             print(f"    跳数: {path_hops}")
#             print(f"ETX: {etx:.4f}")
#             # print(f"    EDT: {path_edt:.6f}")
#     else:
#         print("未找到成功路径")

def main():
    """主函数 - 计算EDT、投递率和最佳平均跳数"""
    print("=== 网络级IBBR算法测试 ===")

    # 直接使用single-IBBR.py中已加载的车辆数据
    if not ibbr.vehicles:
        print("无法获取车辆数据，程序退出")
        return

    print(f"成功获取 {len(ibbr.vehicles)} 个车辆")

    # 创建网络IBBR实例
    network_ibbr = NetworkIBBR(ibbr.vehicles, alpha=0.9, rate=60000000, lambda_param=0.5)

    # 测试参数
    packet_count = 500
    packet_size = 2048
    k = 5
    max_hops = 80

    # ########### 修改部分 ###########
    # 手动指定目标距离（单位根据你的数据确定）
    target_distance = 1000.0  # 这里设置你想要的距离值
    distance_tolerance = 10.0  # 允许的误差范围（±10单位）
    # ########### 修改部分 ###########

    # print(f"\n=== 寻找距离接近 {target_distance} 的五对点（误差±{distance_tolerance}） ===")

    # 计算所有车辆之间的距离
    distances = {}
    for i in range(len(ibbr.vehicles)):
        for j in range(i + 1, len(ibbr.vehicles)):
            if i != j:
                # 计算二维距离（忽略z坐标）
                dist = abs(ibbr.vehicles[i].y - ibbr.vehicles[j].y)
                distances[(i, j)] = dist

    # 筛选出距离在目标范围内的车辆对
    filtered_pairs = []
    for pair, dist in distances.items():
        # 检查距离是否在目标范围内
        if (target_distance - distance_tolerance) <= dist <= (target_distance + distance_tolerance):
            filtered_pairs.append((pair, dist))

    # 按距离与目标值的接近程度排序
    filtered_pairs.sort(key=lambda x: abs(x[1] - target_distance))

    # 选择最接近目标距离的五对点
    selected_pairs = []
    if len(filtered_pairs) >= 70:
        selected_pairs = [pair for pair, _ in filtered_pairs[:70]]
        # print(f"找到 {len(filtered_pairs)} 对符合条件的车辆，已选择最接近的5对")
    else:
        print(f"警告：仅找到 {len(filtered_pairs)} 对符合条件的车辆（需要5对）")
        return

    # 为每对点创建包集合并执行实验
    results = []

    for i, (sender_id, receiver_id) in enumerate(selected_pairs):
        print(f"\n=== 实验 {i + 1}/{len(selected_pairs)}: 车辆{sender_id} -> 车辆{receiver_id} ===")

        # 创建包集合
        packet_set = create_sample_packet_set(sender_id, receiver_id, packet_count, packet_size)

        actual_dist = distances[(sender_id, receiver_id)]
        print(f"发送车辆: {sender_id} -> 接收车辆: {receiver_id}")
        print(f"实际距离: {actual_dist:.1f} (目标: {target_distance} ±{distance_tolerance})")
        print(f"包数量: {packet_count}, 每跳中继数: {k}")

        # 设置全局目标ID，启用统一邻居过滤
        ibbr.set_global_target_id(receiver_id)

        # 重置网络状态
        network_ibbr.global_packet_hops.clear()
        network_ibbr.successful_paths.clear()
        network_ibbr._successful_path_set.clear()
        # network_ibbr.relay_selection_cache.clear()
        # network_ibbr.priority_cache.clear()
        # network_ibbr.relay_set_priority_cache.clear()
        network_ibbr.total_edt = 0.0
        network_ibbr.node_transmission_count.clear()
        network_ibbr.relay_packet_received_count.clear()

        # 执行广播树仿真（测量投递率仿真耗时）
        start_time = time.time()
        t_delivery_start = time.time()
        pdr, avg_hops, _, _, _ = network_ibbr.simulate_delivery_with_duplicates(
                sender_id=sender_id,
                receiver_id=receiver_id,
                packet_set=packet_set,
                k=k,
                max_hops=max_hops
        )
        delivery_time = time.time() - t_delivery_start

        # 计算投递率
        total_sent_packets = len(packet_set.packets)
        if network_ibbr.global_packet_hops:
            successful_count = len(network_ibbr.global_packet_hops)
            delivery_rate = successful_count / total_sent_packets
        else:
            successful_count = 0
            delivery_rate = 0.0

        # 计算ETX
        etx = network_ibbr.calculate_etx()
        
        # 计算Throughput
        throughput = network_ibbr.calculate_throughput()

        execution_time = time.time() - start_time

        # 存储结果
        result = {
                'pair': (sender_id, receiver_id),
                'distance': actual_dist,
                'etx': etx,
                'delivery_rate': delivery_rate,
                'avg_hops': avg_hops,
                'execution_time': execution_time,
                'successful_count': successful_count,
                'throughput': throughput,
                'delivery_time': delivery_time
        }
        results.append(result)

        print(f"\n=== 我们的核心指标结果 ===")
        print(f"  距离：{actual_dist:.1f} (目标: {target_distance})")
        print(f"  ETX: {etx:.4f}")
        print(f"  投递率: {delivery_rate:.4f} ({delivery_rate * 100:.2f}%)")
        print(f"  平均跳数: {avg_hops:.2f}")
        print(f"  Throughput: {throughput:.0f}")
        print(f"  执行时间: {execution_time:.4f} 秒")
        print(f"  投递率仿真耗时: {delivery_time:.4f} 秒")
        print(f"  成功包数: {successful_count}/{packet_count}")

    # 输出所有实验结果
    print(f"\n=== 实验结果汇总（目标距离 {target_distance} ±{distance_tolerance}）===")
    print(f"{'实验':<6} {'发送->接收':<12} {'实际距离':<8} {'ETX':<8} {'投递率':<10} {'平均跳数':<8} {'Throughput':<10} {'成功包数':<10} {'运行时长':<10} {'PDR耗时':<10}")
    print("-" * 90)

    for i, result in enumerate(results):
        sender, receiver = result['pair']
        print(f"{i + 1:<6} {f'{sender}->{receiver}':<12} {result['distance']:<8.1f} "
            f"{result['etx']:<8.4f} {result['delivery_rate']:<10.4f} "
            f"{result['avg_hops']:<8.2f} {result['throughput']:<10.0f} {result['successful_count']:<10} {result['execution_time']:<10.4f} {result['delivery_time']:<10.4f}")

    # 计算平均值
    if results:
        # 过滤掉无效结果（ETX、投递率、平均跳数为0的情况）
        valid_results = []
        for result in results:
            if result['etx'] > 0 and result['delivery_rate'] > 0 and result['avg_hops'] > 0:
                valid_results.append(result)
        
        if valid_results:
            avg_etx = sum(r['etx'] for r in valid_results) / len(valid_results)
            avg_delivery_rate = sum(r['delivery_rate'] for r in valid_results) / len(valid_results)
            avg_hops = sum(r['avg_hops'] for r in valid_results) / len(valid_results)
            avg_throughput = sum(r['throughput'] for r in valid_results) / len(valid_results)
            avg_distance = sum(r['distance'] for r in valid_results) / len(valid_results)
            avg_execution_time = sum(r['execution_time'] for r in valid_results) / len(valid_results)
            avg_delivery_time = sum(r['delivery_time'] for r in valid_results) / len(valid_results)
            
            print(f"有效实验结果数: {len(valid_results)}/{len(results)}")
        else:
            avg_etx = 0.0
            avg_delivery_rate = 0.0
            avg_hops = 0.0
            avg_throughput = 0.0
            avg_distance = sum(r['distance'] for r in results) / len(results)
            avg_execution_time = sum(r['execution_time'] for r in results) / len(results)
            avg_delivery_time = sum(r['delivery_time'] for r in results) / len(results)
            print(f"警告：所有实验结果都无效（ETX、投递率或平均跳数为0）")

        print("-" * 90)
        print(f"{'平均':<6} {'-':<12} {avg_distance:<8.1f} {avg_etx:<8.4f} "
                  f"{avg_delivery_rate:<10.4f} {avg_hops:<8.2f} {avg_throughput:<10.0f} {'-':<10} {avg_execution_time:<10.4f} {avg_delivery_time:<10.4f}")


        print(f"我们的核心指标")
        # print(f"距离: {target_distance:.1f}")
        print(f"车辆数量：{len(ibbr.vehicles)}")
        print(f"平均ETX: {avg_etx:.4f}")
        print(f"平均投递率: {avg_delivery_rate:.4f} ({avg_delivery_rate * 100:.2f}%)")
        print(f"平均跳数: {avg_hops:.2f}")
        print(f"平均Throughput: {avg_throughput:.0f}")
        print(f"平均投递率仿真耗时: {avg_delivery_time:.4f} 秒")
        print(f"平均运行时长: {avg_execution_time:.4f} 秒")

if __name__ == "__main__":
    main()
