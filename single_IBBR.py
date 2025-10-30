import numpy as np
from scipy.integrate import quad
from sklearn.metrics.pairwise import cosine_similarity
from numpy import log10
from scipy.stats import nakagami
import csv
import math
import time
from typing import List, Tuple
from scipy.special import gammainc, gamma  # 用于Nakagami-m模型的Gamma函数
import matplotlib.pyplot as plt
import heapq
from typing import List, Tuple, Set, Dict
from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import minimize
from scipy.optimize import linprog
rate=60000000

# 全局目标节点（用于统一的 y 方向过滤）
GLOBAL_TARGET_ID: Optional[int] = None

def set_global_target_id(tid: Optional[int]):
    global GLOBAL_TARGET_ID
    GLOBAL_TARGET_ID = tid
def complex_integral(f, a, b):
    real_part = quad(lambda t: np.real(f(t)), a, b,limit=200)[0]
    imag_part = quad(lambda t: np.imag(f(t)), a, b,limit=200)[0]
    return real_part + 1j * imag_part
# 全局参数（需要根据实际情况设置）
#如果想在自由空间中的传输范围为500m Ps的值为21.84  30时为1278.37m
Ps = 30   # 发射功率(dBm)
PI = np.pi
lambda_ = 0.0508  # 波长(m)
H = 10.0     # 建筑物高度(m)
W = 10.5     # 建筑物宽度(m)
W_B = 19   # 建筑物中心x坐标(m)
H_v = 1.5    # 车辆高度(m)
R_1=500   #同层链路通信范围
R_2=300       #跨层链路通信范围
P_th = -80  # 接收功率阈值(dBm)（解码成功的最小功率）
G_t=1.0
G_r=1.0
L_p = 12  # 透射损耗(dB)（论文中为常数）
L_r = 8   # 反射损耗(dB)（论文中为常数）
class Point:
    def __init__(self, x=0.0, y=0.0, z=0.0, v=0.0):
        self.x = x
        self.y = y
        self.z = z
        self.v = v

# 初始化车辆列表
vehicles = []
try:
    with open("E:/数据/数据/380.csv", "r", encoding="utf-8") as file:
    #with open("D:/Doc/VS_code/vehicle_with_speed.csv", "r", encoding="utf-8") as file:
    #with open("C:/Users/23532/Desktop/vehicle_bridge_scene.csv", "r", encoding="utf-8") as file:
        reader = csv.reader(file)
        next(reader)  # 跳过表头

        for row in reader:
            if len(row) != 4:
                continue
            try:
                x, y, z, v = map(float, row)
                vehicles.append(Point(x, y, z, v))
            except ValueError:
                continue

    print(f"✅ 成功读取 {len(vehicles)} 个车辆点")
except FileNotFoundError:
    print("❌ 错误：找不到文件 vehicle_with_speed.csv")
except Exception as e:
    print(f"❌ 发生错误：{e}")

def get_useful_neighbors_3d(i: int,
                            vehicles: List[Point],
                            R_same: float = 500.0,
                            R_cross: float = 300.0,
                            z_eps: float = 1e-6,
                            return_indices: bool = False) -> List[Point] | Tuple[List[int], List[Point]]:
    """
    三维距离版本：
      - 同层(z相等)阈值 R_same；跨层阈值 R_cross
      - 必须满足 y_j - y_i > 10
      - 距离使用三维欧氏距离
    """
    if i < 0 or i >= len(vehicles):
        raise IndexError(f"车辆索引 i={i} 越界（共有 {len(vehicles)} 个点）")

    vi = vehicles[i]
    nbr_pts: List[Point] = []
    nbr_idx: List[int] = []

    for j, vj in enumerate(vehicles):
        if j == i:
            continue

        # y方向需领先 > 10
        if (vj.y - vi.y) <= 10.0:
            continue

        # 同层/跨层选择不同半径（用z_eps判断同层）
        same_layer = abs(vj.z - vi.z) <= z_eps
        R = R_same if same_layer else R_cross

        # 三维距离
        dx = vj.x - vi.x
        dy = vj.y - vi.y
        dz = vj.z - vi.z
        d3 = math.sqrt(dx*dx + dy*dy + dz*dz)

        if d3 <= R:
            nbr_pts.append(vj)
            nbr_idx.append(j)

    # 若设置全局目标，则执行基于目标 y 的二次过滤（只保留 y_j <= y_target 的邻居）
    if GLOBAL_TARGET_ID is not None and 0 <= GLOBAL_TARGET_ID < len(vehicles):
        y_target = vehicles[GLOBAL_TARGET_ID].y
        if return_indices:
            filtered_pairs = [(idx, pt) for idx, pt in zip(nbr_idx, nbr_pts) if pt.y <= y_target]
            if filtered_pairs:
                nbr_idx, nbr_pts = zip(*filtered_pairs)
                nbr_idx, nbr_pts = list(nbr_idx), list(nbr_pts)
            else:
                nbr_idx, nbr_pts = [], []
        else:
            nbr_pts = [pt for pt in nbr_pts if pt.y <= y_target]

    return (nbr_idx, nbr_pts) if return_indices else nbr_pts

#获取有效邻居节点的y坐标
def get_sorted_neighbor_y_vector(i: int,
                                 vehicles: List[Point],
                                 R_same: float = 500.0,
                                 R_cross: float = 300.0,
                                 z_eps: float = 1e-6):
    """
    获取车辆 i 的有效邻居节点，按 y 值递减排序，并返回 (节点序号, y值) 向量
    """
    # 获取邻居索引和邻居 Point 对象
    nbr_idx, nbr_pts = get_useful_neighbors_3d(
        i, vehicles, R_same=R_same, R_cross=R_cross, z_eps=z_eps, return_indices=True
    )


    # 生成 (节点序号, y值) 列表
    idx_y_list = [(idx, p.y) for idx, p in zip(nbr_idx, nbr_pts)]

    # 按 y 值递减排序
    idx_y_list.sort(key=lambda x: x[1], reverse=True)

    return idx_y_list

def get_sorted_neighbor_id_vector(i: int,
                                 vehicles: List[Point],
                                 R_same: float = 500.0,
                                 R_cross: float = 300.0,
                                 z_eps: float = 1e-6):
    """
    获取车辆 i 的有效邻居节点，按节点编号（索引）升序排序，并返回 (节点序号, y值) 向量
    """
    # 获取邻居索引和邻居 Point 对象
    nbr_idx, nbr_pts = get_useful_neighbors_3d(
        i, vehicles, R_same=R_same, R_cross=R_cross, z_eps=z_eps, return_indices=True
    )


    # 生成 (节点序号, y值) 列表
    idx_y_list = [(idx, p.y) for idx, p in zip(nbr_idx, nbr_pts)]

    # 按节点编号（索引）升序排序
    idx_y_list.sort(key=lambda x: x[0])  # x[0] 是节点编号

    return idx_y_list


#2---各种功率计算
#直射功率计算
def compute_los_power(tx, rx):
    d = np.sqrt((tx.x-rx.x)**2 + (tx.y-rx.y)**2 + (tx.z-rx.z)**2)
    if d <= 0: 
        return -120.0
    path_loss = 20 * log10(4 * PI * d / lambda_)
    return Ps - path_loss-6  # 可按需再减一个小的阴影衰落余量（比如 3~6 dB）
# 透射功率计算（修正：补充天线增益）
def compute_penetration(tx, rx):
    distance = np.sqrt((tx.x - rx.x)**2 + (tx.y - rx.y)** 2 + (tx.z - rx.z)**2)
    if distance <= 0:
        return -100  # 距离为0时无效
    # 论文公式：P_p(dBm) = Ps + 10log10((λ/(4πd))² * Gt*Gr) - Lp
    path_loss = 20 * log10(4 * PI * distance / lambda_)  # 路径损耗(dB)
    gain_term = 10 * log10(G_t * G_r)  # 增益项(dB)
    return Ps - path_loss + gain_term - L_p

# 反射功率计算（左侧，修正x坐标错误）
def compute_reflection_left(tx, rx):
    # 论文中左侧反射条件：H_v/(H) > (W/2 - x_r)/(W_B - x_t - x_r)
    if H_v * (W_B - tx.x - rx.x) <= H * (W / 2 - rx.x):
        return -100  # 不满足反射条件
    # 左侧反射路径距离：sqrt((y_r-y_t)² + H² + (W_B + x_t + x_r)²)
    distance = np.sqrt(
        (tx.y - rx.y)** 2 + H**2 + (W_B + tx.x + rx.x)** 2
    )
    path_loss = 20 * log10(4 * PI * distance / lambda_)
    return Ps - path_loss - L_r

# 反射功率计算（右侧，修正x坐标错误）
def compute_reflection_right(tx, rx):
    # 论文中右侧反射条件：H_v/(H) > (W/2 - x_r)/(W_B - x_t - x_r)
    if H_v * (W_B - tx.x - rx.x) <= H * (W / 2 - rx.x):
        return -100  # 不满足反射条件
    # 右侧反射路径距离：sqrt((y_r-y_t)² + H² + (W_B - x_t - x_r)²)
    distance = np.sqrt(
        (tx.y - rx.y)** 2 + H**2 + (W_B - tx.x - rx.x)** 2
    )
    path_loss = 20 * log10(4 * PI * distance / lambda_)
    return Ps - path_loss - L_r

# 绕射功率计算（左侧）
def compute_diffraction_left(tx, rx):
    # 论文中绕射距离分量
    R = np.sqrt((tx.y - rx.y)** 2 + H**2)  # YZ平面距离
    D_rx = (H_v / H) * R
    D_tx = R - D_rx

    # 绕射角度相关参数（论文定义）
    if tx.x > rx.x:
        h_tx = 0
        h_rx = tx.x - rx.x
        h_s = W / 2 + tx.x
    else:
        h_tx = rx.x - tx.x
        h_rx = 0
        h_s = W / 2 + rx.x

    # 绕射路径总距离
    d_s = np.sqrt(D_tx**2 + (h_s - h_tx)** 2)
    d_r = np.sqrt(D_rx**2 + (h_s - h_rx)** 2)
    distance = d_s + d_r

    # 绕射角θ_d和Fresnel参数vF
    theta_d = np.arctan((h_s - h_tx) / D_tx) + np.arctan((h_s - h_rx) / D_rx)
    vF = (theta_d / H) * np.sqrt(
        (2 * R * H_v * (H - H_v)) / lambda_
    )

    # 绕射损耗L_d（论文公式）
    integrand = lambda t: np.exp(1j * (-PI * t**2 / 2.0))
    integral = complex_integral(integrand, 0, vF)
    term = 0.5 - (np.exp(1j * PI / 4.0) / np.sqrt(2.0)) * integral
    magnitude = np.abs(term)
    L_d = -20.0 * log10(magnitude) if magnitude > 0 else 100  # 避免log(0)

    # 绕射功率计算
    path_loss = 20 * log10(4 * PI * distance / lambda_)
    return Ps - path_loss - L_d

# 绕射功率计算（右侧）
def compute_diffraction_right(tx, rx):
    R = np.sqrt((tx.y - rx.y)** 2 + H**2)  # YZ平面距离
    D_rx = (H_v / H) * R
    D_tx = R - D_rx

    # 绕射角度相关参数（论文定义）
    if tx.x > rx.x:
        h_tx = tx.x - rx.x
        h_rx = 0
        h_s = W / 2 - rx.x
    else:
        h_tx = 0
        h_rx = rx.x - tx.x
        h_s = W / 2 - tx.x

    # 绕射路径总距离
    d_s = np.sqrt(D_tx**2 + (h_s - h_tx)** 2)
    d_r = np.sqrt(D_rx**2 + (h_s - h_rx)** 2)
    distance = d_s + d_r

    # 绕射角θ_d和Fresnel参数vF
    theta_d = np.arctan((h_s - h_tx) / D_tx) + np.arctan((h_s - h_rx) / D_rx)
    vF = (theta_d / H) * np.sqrt(
        (2 * R * H_v * (H - H_v)) / lambda_
    )

    # 绕射损耗L_d（论文公式）
    integrand = lambda t: np.exp(1j * (-PI * t**2 / 2.0))
    integral = complex_integral(integrand, 0, vF)
    term = 0.5 - (np.exp(1j * PI / 4.0) / np.sqrt(2.0)) * integral
    magnitude = np.abs(term)
    L_d = -20.0 * log10(magnitude) if magnitude > 0 else 100  # 避免log(0)

    # 绕射功率计算
    path_loss = 20 * log10(4 * PI * distance / lambda_)
    return Ps - path_loss - L_d

# Nakagami-m模型计算单路径接收概率（论文公式）
def nakagami_probability(power_dbm, m):
    # 功率转换：dBm -> mW
    power_mw = 10 **(power_dbm / 10)
    th_mw = 10** (P_th / 10)
    if power_mw <= 0:
        return 0.0
    # 论文公式：P = 1 - Γ(m, m*th_mw/power_mw) / Γ(m)
    x = m * th_mw / power_mw
    return 1 - gammainc(m, x)  # gammainc为正则化不完全Gamma函数


# 传入：每条路径的平均功率（dBm）与该路径的 m_j；门限 P_th（dBm） 这个是验证函数，用于通过功率获取五个信号路径上的收包率
def pdr_crosslayer_mismatch_m(paths_dbm, m_list, P_th_dbm):
    # 1) dBm -> 线性功率 Ω_j
    Omega = np.array([10**(p/10.0) for p in paths_dbm], dtype=float)
    m_arr = np.array(m_list, dtype=float)
    # 去掉无效项
    mask = np.isfinite(Omega) & (Omega > 0) & np.isfinite(m_arr) & (m_arr > 0)
    if not mask.any():
        return 0.0
    Omega = Omega[mask]; m_arr = m_arr[mask]
    # 2) 等效参数
    Omega_eff = float(Omega.sum())
    m_eff = float((Omega_eff**2) / ((Omega**2 / m_arr).sum()))
    # 3) 功率阈值法：x = m_eff * (Pth / Omega_eff)
    Pth_lin = 10**(P_th_dbm/10.0)
    x = m_eff * (Pth_lin / Omega_eff)
    # 4) 尾概率
    try:
        from scipy.special import gammaincc
        return float(gammaincc(m_eff, x)) if abs(m_eff-1.0) > 1e-12 else float(np.exp(-x))
    except Exception:
        # 简单兜底
        return float(np.exp(-x)) if abs(m_eff-1.0) < 1e-12 else float(max(0.0, 1.0 - x))


# 3----通信概率向量的获取
#计算车辆之间的通信概率
def compute_pij_adaptive(tx, rx, R1=500.0):
    d_ij = np.sqrt((tx.x - rx.x)**2 + (tx.y - rx.y)**2 + (tx.z - rx.z)**2)
    if d_ij>500:
      return 0
    if d_ij<10:
        return 0
    alpha = 1.0 if abs(tx.z - rx.z) < 1e-6 else 0.0  # same layer if z is (almost) equal

    p_los=compute_los_power(tx,rx)
    prob_los = nakagami_probability(p_los, 3)

    #同层
    term1 = alpha*prob_los
    #跨层
     # 计算5条路径的功率
    p_penetrate = compute_penetration(tx, rx)
    p_diff_left = compute_diffraction_left(tx, rx)
    p_diff_right = compute_diffraction_right(tx, rx)
    p_reflect_left = compute_reflection_left(tx, rx)
    p_reflect_right = compute_reflection_right(tx, rx)
        
    powers = [p_penetrate, p_diff_left, p_diff_right, p_reflect_left, p_reflect_right]
    m_list = [1.0, 0.8, 0.8, 1.0, 1.0]  # 各路径的Nakagami参数
    prob_cross=pdr_crosslayer_mismatch_m(powers,m_list,P_th) 

    term2 = (1 - alpha)* prob_cross
    p = term1 + term2
    # 数值裁剪
    if p < 0.0: p = 0.0
    if p > 1.0: p = 1.0
    return float(p)

def get_neighbor_prob_vector(i: int,
                             neighbor_indices: list[int],
                             vehicles: list[Point],
                             show: bool = True) -> list[tuple[int, tuple[float, float, float], float]]:
    """
    已知车辆 i 的邻居编号列表，计算 (邻居编号, 坐标(x,y,z), 通信概率) 列表，按概率降序
    show=True 时直接打印结果
    """
    vi = vehicles[i]
    prob_list = []
    for j in neighbor_indices:
        vj = vehicles[j]
        pij = compute_pij_adaptive(vi, vj)
        coord = (vj.x, vj.y, vj.z)
        prob_list.append((j, coord, pij))

    # 按概率降序
    prob_list.sort(key=lambda x: x[2], reverse=True)

    if show:
        print(f"\n车辆 {i} 的邻居通信概率(降序):")
        for nbr_id, coord, prob in prob_list:
            print(f"  邻居车辆 {nbr_id} 坐标={coord} -> 概率 = {prob:.4f}")

    return prob_list

def build_neighbor_correlation_matrix(i: int,
                                      neighbor_indices: list[int],
                                      vehicles: list[Point],
                                      z_eps: float = 1e-6,
                                      P_th_dBm: float = None):
    """
    为车辆 i 的邻居集合构建相关性矩阵。
    输入:
        i: 车辆 i 的编号
        neighbor_indices: i 的有效邻居编号列表（已知）
        vehicles: 全部车辆的 Point 列表
        z_eps: 判断同层的 z 容差
        P_th_dBm: 可选，若不为 None，则在计算 5 维向量时仅对 power>=P_th_dBm 的路径
                  计算收包率；否则所有路径都计算（可得到更平滑的相似度）
    返回:
        C: (n x n) 的相关性矩阵 (numpy.ndarray)，邻居顺序与 neighbor_indices 一致
    依赖:
        compute_pij_adaptive, compute_penetration, compute_diffraction_left/right,
        compute_reflection_left/right, nakagami_probability, 全局 P_th (若未传入 P_th_dBm)
    """
    n = len(neighbor_indices)
    C = np.zeros((n, n), dtype=float)
    if n == 0:
        return C

    vi = vehicles[i]

    # 1) 预计算：同层标记、p_ij、以及跨层的 5 维概率向量 P^(j)
    same_layer_flags = []
    pij_list = []
    P5_list = []  # 仅对跨层有效；同层时放 None

    # Nakagami m 参数（与之前一致）
    m_list = [1.0, 0.8, 0.8, 1.0, 1.0]

    for j in neighbor_indices:
        vj = vehicles[j]
        same_j = (abs(vj.z - vi.z) <= z_eps)
        same_layer_flags.append(same_j)

        # p_ij：用于同层/混合情况
        pij = compute_pij_adaptive(vi, vj)
        pij_list.append(float(pij))

        if same_j:
            P5_list.append(None)
        else:
            # 5 条路径接收功率
            p_penetrate   = compute_penetration(vi, vj)
            p_diff_left   = compute_diffraction_left(vi, vj)
            p_diff_right  = compute_diffraction_right(vi, vj)
            p_ref_left    = compute_reflection_left(vi, vj)
            p_ref_right   = compute_reflection_right(vi, vj)
            powers_dbm = [p_penetrate, p_diff_left, p_diff_right, p_ref_left, p_ref_right]

            # 计算 5 维收包率向量
            probs = []
            for p_dbm, m in zip(powers_dbm, m_list):
                if (P_th_dBm is not None) and (p_dbm < P_th_dBm):
                    probs.append(0.0)
                else:
                    probs.append(float(nakagami_probability(p_dbm, m)))
            P5_list.append(np.array(probs, dtype=float))

    # 2) 组装相关性矩阵
    for a in range(n):
        C[a, a] = 1.0  # 自相关
        for b in range(a + 1, n):
            same_a = same_layer_flags[a]
            same_b = same_layer_flags[b]

            if same_a or same_b:
                # 同层-同层 或 同层-跨层（混合）：p_ij * p_ik
                rho = pij_list[a] * pij_list[b]
            else:
                # 跨层-跨层：5 维收包率向量的余弦相似度
                va = P5_list[a]
                vb = P5_list[b]
                # 防除零
                na = float(np.linalg.norm(va))
                nb = float(np.linalg.norm(vb))
                if na == 0.0 or nb == 0.0:
                    rho = 0.0
                else:
                    rho = float(np.dot(va, vb) / (na * nb))

            C[a, b] = C[b, a] = rho

    return C

#矫正后的W的矩阵
def compute_W_matrix(i: int,
                     p_vec: list[float],
                     corr_matrix: np.ndarray,
                     R: float | list[float] | np.ndarray,
                     eps: float = 1e-12) -> np.ndarray:
    """
    计算冗余惩罚矩阵 W：
        W_{jℓ} = sqrt(a_j * a_ℓ) / Z * ρ_{jℓ},  j≠ℓ；  W_{jj}=0
    其中 a_j = p_ij * R_ij,  Z = sum_{m<n} p_im * p_in

    参数
    ----
    i : int
        车辆 i 的编号（占位，不参与运算，保留接口一致性）
    p_vec : list[float]
        按邻居顺序排列的 p_ij（长度 n）
    corr_matrix : np.ndarray
        n×n 的相关性矩阵 ρ
    R : float | list[float] | np.ndarray
        物理层速率。可为常数（所有链路相同）或长度为 n 的向量（逐链路）。
    eps : float
        数值稳定阈值

    返回
    ----
    W : np.ndarray
        n×n 的冗余惩罚矩阵
    """
    R=60
    p = np.asarray(p_vec, dtype=float)
    n = p.size
    if corr_matrix.shape != (n, n):
        raise ValueError("p_vec 长度与 corr_matrix 尺寸不匹配。")

    # 处理 R：标量广播或向量
    if np.isscalar(R):
        r = np.full(n, float(R), dtype=float)
    else:
        r = np.asarray(R, dtype=float)
        if r.size != n:
            raise ValueError("R 的长度应与 p_vec 相同，或传入标量。")

    # a_j = p_ij * R_ij
    a = p * r  # 逐元素相乘
    # Z = sum_{m<n} p_m p_n = 0.5 * ( (sum p)^2 - sum(p^2) )
    sum_p = float(np.sum(p))
    sum_p2 = float(np.sum(p * p))
    Z = 0.5 * (sum_p * sum_p - sum_p2)

    if Z <= eps:
        # 无有效成对概率，返回全零（避免除零）
        return np.zeros_like(corr_matrix, dtype=float)

    # 计算 sqrt(a_j a_l) 的外积并取平方根
    # 等价于: np.sqrt(np.outer(a, a))
    sqrt_a_outer = np.sqrt(np.outer(a, a))

    # W = (ρ ⊙ sqrt(a a^T)) / Z，且对角线为 0
    W = (corr_matrix * sqrt_a_outer) / Z
    np.fill_diagonal(W, 0.0)
    return W

def compute_edt_max(i: int,
                    neighbor_indices: list[int],
                    vehicles: list[Point],
                    k: int,
                    rate: float) -> float:
    """
    利用get_neighbor_prob_vector计算EDT_max
    参数：
        i: 车辆i的索引
        neighbor_indices: 车辆i的邻居编号列表
        vehicles: 包含所有车辆坐标的列表
        k: 选取的前k个最大概率的邻居数量
        rate: 传输速率（bits/s）
    返回：
        EDT_max值
    """
    # 获取按概率降序排列的邻居列表
    prob_list = get_neighbor_prob_vector(i, neighbor_indices, vehicles, show=False)
    
    # 检查k的有效性，如果k超过邻居数量，则使用所有邻居
    actual_k = min(k, len(prob_list))
    if actual_k <= 0:
        return 0.0
    
    # 提取前actual_k个概率并求和
    sum_p = sum(item[2] for item in prob_list[:actual_k])
    
    # 计算EDT_max
    edt_max = sum_p * rate
    return edt_max


# === 2) 示例调用 ===
# i     : 发送车辆索引
# k     : 需要选择的候选个数（与你论文里的一致）
# rate  : 物理层速率（如 60e6）
# lam   : 论文里的 λ（在 EDT 与 EPA 的权衡系数）
i, k, rate, lam = 0, 5, 60_000_000, 0.5



def compute_EPA_topK(i: int,
                     vehicles: list,   # List[Point]
                     k: int,
                     R_same: float = 500.0,
                     R_cross: float = 300.0,
                     z_eps: float = 1e-6) -> float:
    """
    计算 EPA(β)：EPA = (前K个最大的 p_ij * y_ij 之和) / K
    - y_ij = y_j - y_i
    - 分母固定为 K
    """
    assert k > 0, "K 必须为正整数"
    K = float(k)

    vi = vehicles[i]
    y_i = vi.y

    # 找所有合法邻居
    neighbors = get_sorted_neighbor_y_vector(
        i, vehicles, R_same=R_same, R_cross=R_cross, z_eps=z_eps
    )  # 返回 [(nid, y_j), ...]，按 y 值递减

    # 计算每个邻居的 p_ij*y_ij
    scores = []
    for nid, y_j in neighbors:
        vj = vehicles[nid]
        p_ij = float(compute_pij_adaptive(vi, vj))
        y_ij = y_j - y_i
        scores.append(p_ij * y_ij)

    if len(scores) == 0:
        return 0.0

    # 取前 K 个最大的 p_ij*y_ij
    topK_scores = sorted(scores, reverse=True)[:k]

    # EPA = 分子 / K
    EPA = sum(topK_scores) / K
    return EPA

@dataclass
class CoreContext:
    all_neighbor_list: List[int]
    p_vec: np.ndarray
    rho: np.ndarray
    edt_max: float
    epa_max:float
    W: np.ndarray
    a: np.ndarray
    y:np.ndarray

def build_core_context(i: int, vehicles: List[Point], k: int, rate: float) -> CoreContext:
    """
    为车辆 i 构建计算所需的核心变量集合。更改 k 或 rate 时，重新构建以保持一致性。
    """
    all_nbr_idx, _ = get_useful_neighbors_3d(i, vehicles, return_indices=True)
    all_neighbor_list = list(all_nbr_idx)

    edt_max = compute_edt_max(i, all_neighbor_list, vehicles, k, rate)
    epa_max=compute_EPA_topK(i, vehicles, k)
    
    p_vec = np.array([compute_pij_adaptive(vehicles[i], vehicles[j]) for j in all_neighbor_list], dtype=float)
    rho = build_neighbor_correlation_matrix(i, all_neighbor_list, vehicles)
    W=compute_W_matrix(i, p_vec, rho, rate)
    a,y=compute_a_y_vectors(i, all_neighbor_list, vehicles, rate)



    return CoreContext(
        all_neighbor_list=all_neighbor_list,
        p_vec=p_vec,
        rho=rho,
        edt_max=edt_max,
        epa_max=epa_max,
        W=W,
        a=a,
        y=y
    )

import numpy as np
from typing import List, Tuple


#得到a=p_ij*rate y=p_ij*(y_j-y_i)
def compute_a_y_vectors(i: int,
                        neighbor_indices: List[int],
                        vehicles: List["Point"],
                        R: float,
                        forward_only: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    计算 CCQO 目标函数中的两个向量参数:
        a_j = p_ij * R
        y_j = p_ij * (y_j - y_i)

    参数
    ----
    i : int
        发送车辆索引
    neighbor_indices : List[int]
        邻居编号（顺序将用于输出向量对齐）
    vehicles : List[Point]
        车辆列表；Point 需含 .y 坐标
    R : float
        统一物理层速率（标量）
    forward_only : bool
        若为 True，则对 y_j <= y_i 的邻居将其贡献置 0（与前向约束一致）

    返回
    ----
    a : np.ndarray  (n,)
        a_j = p_ij * R
    y : np.ndarray  (n,)
        y_j = p_ij * (y_j - y_i)
    p_vec : np.ndarray  (n,)
        方便你留用的 p_ij 向量
    """
    vi = vehicles[i]
    y_i = float(vi.y)

    a_list, y_list, p_list = [], [], []
    for j in neighbor_indices:
        vj = vehicles[j]
        p_ij = float(compute_pij_adaptive(vi, vj))  # 你已有的统一PDR模型
        dy   = float(vj.y - y_i)

        if forward_only and dy <= 0:
            # 不满足前进条件的候选在 a / y 上不给贡献
            p_ij_eff = 0.0
        else:
            p_ij_eff = p_ij

        a_list.append(p_ij_eff * R)
        y_list.append(p_ij_eff * dy)
        p_list.append(p_ij)          # 原始 p_ij 也返回，便于其它模块使用

    a = np.asarray(a_list, dtype=float)
    y = np.asarray(y_list, dtype=float)
    # p_vec = np.asarray(p_list, dtype=float)
    return a, y

def compute_Q_using_core(i: int, k: int, rate: float, lam: float, eps: float = 1e-12):
    """
    基于论文公式：
      C1 = (1 - λ) / (EDT_max + ε)
      Q  = C1 * W
    其中 W 由 a_j = π_ij * R_ij 与相关系数 ρ 组合得到。
    """
    ctx = build_core_context(i, vehicles, k, rate)   # 里面已构造 W 和 edt_max
    C1  = (1.0 - lam) / max(ctx.edt_max, eps)
    Q   = C1 * ctx.W
    return Q, ctx  # 返回 Q 以及上下文（含候选节点顺序等）

def plot_Q_heatmap(Q: np.ndarray, title: str = "Q heatmap", node_labels=None):
    """
    画 Q 的热图；可选显示候选节点的索引标签
    """
    plt.figure(figsize=(6, 5))
    im = plt.imshow(Q, interpolation="nearest", aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title)
    if node_labels is not None:
        plt.xticks(range(len(node_labels)), node_labels, rotation=90)
        plt.yticks(range(len(node_labels)), node_labels)
    plt.tight_layout()
    plt.show()

def plot_Q_spectrum(Q: np.ndarray, title: str = "Eigenvalues of Q"):
    """
    画特征值分布，辅助你检查 Q 的半正定性（应为非负，考虑数值容差）
    """
    w = np.linalg.eigvalsh(0.5*(Q+Q.T))  # 防止数值非对称
    plt.figure(figsize=(6, 3))
    plt.plot(w, marker="o", linestyle="none")
    plt.axhline(0, linewidth=1)
    plt.title(title)
    plt.xlabel("index")
    plt.ylabel("eigenvalue")
    plt.tight_layout()
    plt.show()
Q, ctx = compute_Q_using_core(i=i, k=k, rate=rate, lam=lam)
plot_Q_heatmap(Q, title=f"Q (i={i}, k={k}, λ={lam})", node_labels=ctx.all_neighbor_list)
plot_Q_spectrum(Q, title="Eigenvalues of Q")


#目标函数的Q
def compute_L(i:int,
              beta: np.ndarray,
              alpha: float,
              edt_max: float,
              epa_max: float,
              W: np.ndarray,
              y: np.ndarray,
              a:np.ndarray) -> float:
    """
    计算目标函数 L(β) = 1/2 * β^T·ÎQ·β + β^T·ŷ + C2
    
    参数:
        beta: β向量 (numpy数组)
        alpha: 混合参数α
        rate: 传输速率常数 (bits/s)
        edt_max: 已计算的EDT_max值
        lambda_param: 常数λ
        W: 矩阵W (numpy二维数组)
        p: p向量 (numpy数组)
        y: y向量 (numpy数组)
        k: 选取的前k个概率值数量
        d_max: 最大距离d_max
        y_i: 标量y_i
    
    返回:
        目标函数L(β)的值
    """
    # 计算中间变量
    C1 = (1-alpha) / edt_max
    C2 = alpha / epa_max
    
    # 计算ÎQ和ŷ
    hat_Q = C1 * W
    #其实就是C
    hat_y = C1*a+C2*y

    hat_y=-hat_y
    # 计算二次项: 1/2 * β^T·ÎQ·β
    quadratic_term = 0.5 * np.dot(beta.T, np.dot(hat_Q, beta))
    
    # 计算线性项: β^T·ŷ
    linear_term = np.dot(beta, hat_y)
    
    # 目标函数值
    L = quadratic_term + linear_term
    
    return L

def SFS_algorithm_maximize_L(i: int,
                            vehicles: List[Point],
                            k: int,
                            alpha: float,
                            rate: float,
                            flag_vector=None,
                            R_same: float = 500.0,
                            R_cross: float = 300.0,
                            z_eps: float = 1e-6,
                            max_iterations: int = 100,
                            context: Optional[CoreContext] = None) -> Tuple[List[int], float]:
    """
    SFS算法：最小化目标函数L的Sequential Forward Selection算法
    
    根据论文Algorithm 2，针对最小化目标函数L进行调整：
    - G(s) = L(I\{s}) - L(I)：移除节点s后的增益（值越小越好）
    - R(s) = L(I_hat) - L(I_hat ∪ {s})：添加节点s后的减少量（值越大越好）
    
    参数:
        i: 车辆i的索引
        vehicles: 所有车辆的列表
        k: 需要选择的邻居数量
        alpha: 混合参数α
        rate: 传输速率常数 (bits/s)
        lambda_param: 常数λ
        R_same: 同层通信范围阈值
        R_cross: 跨层通信范围阈值
        z_eps: 判断同层的z坐标容差
        max_iterations: 最大迭代次数
        
    返回:
        (I_star, L_star): 最优邻居集合和对应的目标函数值
    """
    # 获取所有可用邻居
    if flag_vector is None:
        # 无约束时，使用所有邻居
        all_nbr_idx, _ = get_useful_neighbors_3d(i, vehicles, return_indices=True)
        must_select = set()
        undecided = set(all_nbr_idx)
        must_exclude = set()
    else:
        # 按标志向量划分
        must_select = set(flag_vector.get_selected())  # flag=1（必须选中）
        undecided = set(flag_vector.get_undecided())   # flag=0（未决定）
        must_exclude = set(flag_vector.get_excluded()) # flag=-1（必须排除）

    current_set = must_select.copy()
    remaining_slots = k - len(current_set)

    # 如果必须选中的节点已超过k，直接返回
    if remaining_slots < 0:
        print(f"警告：必须选中的节点数 {len(current_set)} > k={k}，无法满足约束")
        return list(current_set), compute_L_for_set(i, current_set, vehicles, alpha, rate, k)

    # 获取未决定节点（flag=0）的概率列表（已按概率降序排序）
    prob_list = get_neighbor_prob_vector(i, list(undecided), vehicles, show=False)
    
    # 选择top remaining_slots个未决定节点
    selected_from_undecided = [item[0] for item in prob_list[:remaining_slots]]
    current_set.update(selected_from_undecided)

    # 构建/复用上下文
    if context is None:
        context = build_core_context(i, vehicles, k, rate)

    # --- 初始化SFS算法 ---
    I = current_set.copy()
    L_current = compute_L_for_set(i, I, vehicles, alpha, rate, k, context)
    # print(f"初始集合: {I} (包含 {len(must_select)} 个flag=1节点 + {remaining_slots} 个高概率flag=0节点)")
    # print(f"初始目标值: {L_current:.6f}")

    # 所有候选节点（排除flag=-1）
    A = must_select | undecided
    iteration = 0
    improved = True
    
    while improved and iteration < max_iterations:
        improved = False
        iteration += 1
        # print(f"\n=== 迭代 {iteration} ===")
        
        # 步骤2：(Drop) 找到使G(s)最小的邻居j
        # 对于最小化L：G(s) = L(I\{s}) - L(I)，最小化G(s)意味着移除对L贡献最小的邻居
        min_gain = float('inf')
        j_to_drop = None
        
        for s in I:
            # 不能移除必须选中的节点（flag=1）
            if s in must_select:
                continue
                
            I_without_s = I - {s}
            # 确保移除后仍有足够的邻居进行计算
            if len(I_without_s) < 1:  # 至少保留1个邻居
                continue
            L_without_s = compute_L_for_set(i, I_without_s, vehicles, alpha, rate, k, context)
            gain = L_without_s - L_current  # G(s) = L(I\{s}) - L(I)
            
            if gain < min_gain:
                min_gain = gain
                j_to_drop = s
        
        if j_to_drop is None:
            break
            
        # 创建I_hat = I \ {j}
        I_hat = I - {j_to_drop}
        # print(f"Drop邻居 {j_to_drop}, 损失: {min_gain:.6f}")
        
        # 步骤3：(Pick) 找到使R(s)最大的邻居i
        # 对于最小化L：R(s) = L(I_hat) - L(I_hat ∪ {s})，最大化R(s)意味着选择对L贡献最大的邻居
        max_reduction = float('-inf')
        i_to_add = None
        
        for s in A - I:
            I_hat_with_s = I_hat | {s}
            L_with_s = compute_L_for_set(i, I_hat_with_s, vehicles, alpha, rate,k, context)
            L_hat_value = compute_L_for_set(i, I_hat, vehicles, alpha, rate, k, context)
            reduction = L_hat_value - L_with_s  # R(s) = L(I_hat) - L(I_hat ∪ {s})
            
            if reduction > max_reduction:
                max_reduction = reduction
                i_to_add = s
        
        if i_to_add is None:
            break
            
        # print(f"Pick邻居 {i_to_add}, 增加: {max_reduction:.6f}")
        
        # 步骤4：检查是否改善
        I_new = I_hat | {i_to_add}
        L_new = compute_L_for_set(i, I_new, vehicles, alpha, rate,  k, context)
        
        # print(f"新集合: {I_new}")
        # print(f"新目标函数值: {L_new:.6f}")
        
        # 步骤5：如果改善则更新，否则终止
        if L_new < L_current:  # 对于最小化问题，值越小越好
            I = I_new
            L_current = L_new
            improved = True
            # print(f"✓ 改善目标函数，更新集合")
        else:
            # print(f"✗ 未改善目标函数，算法终止")
            break
    
    # print(f"\n=== SFS算法完成 ===")
    # print(f"最终邻居集合: {I}")
    # print(f"最终目标函数值: {L_current:.6f}")
    # print(f"总迭代次数: {iteration}")
    
    return list(I), L_current

def compute_L_for_set(i: int,
                     neighbor_set: set,
                     vehicles: List[Point],
                     alpha: float,
                     rate: float,
                     k: int,
                     context: Optional[CoreContext] = None) -> float:
    """
    计算给定邻居集合的目标函数L值
    
    参数:
        i: 车辆i的索引
        neighbor_set: 邻居集合（SFS算法选中的邻居）
        vehicles: 所有车辆的列表
        alpha: 混合参数α
        rate: 传输速率常数
        lambda_param: 常数λ
        k: 选取的前k个概率值数量
        
    返回:
        目标函数L的值
    """
    if len(neighbor_set) == 0:
        return 0.0

    if context is None:
        context = build_core_context(i, vehicles, k, rate)

    all_neighbor_list = context.all_neighbor_list

    # 构建beta向量：选中的邻居为1，未选中的邻居为0
    beta = np.zeros(len(all_neighbor_list))
    for j, neighbor_idx in enumerate(all_neighbor_list):
        if neighbor_idx in neighbor_set:
            beta[j] = 1.0

    # 计算目标函数L
    L_value = compute_L(
        i,
        beta,
        alpha,
        context.edt_max,
        context.epa_max,
        context.W,
        context.y,
        context.a
    )

    return L_value

class FlagVector:
    """
    标志向量类：管理分支定界算法中的节点状态
    flags: 0=未决定, 1=已选中, -1=已排除, 2=已被剪枝(不可能产生更好解)
    """
    def __init__(self, flags: List[int], candidate_indices: List[int]):
        self.flags = flags.copy()
        self.candidate_indices = candidate_indices.copy()
        self.score = float('inf')  # 用于优先队列排序
    
    def __lt__(self, other):
        # 实现最大堆行为（优先处理评分高的节点）
        return self.score < other.score
    
    def get_selected(self) -> List[int]:
        """获取已选中的节点索引"""
        return [self.candidate_indices[i] for i, flag in enumerate(self.flags) if flag == 1]
    
    def get_undecided(self) -> List[int]:
        """获取未决定的节点索引（排除已被剪枝的节点）"""
        return [self.candidate_indices[i] for i, flag in enumerate(self.flags) if flag == 0]
    
    def get_excluded(self) -> List[int]:
        """获取已排除的节点索引"""
        return [self.candidate_indices[i] for i, flag in enumerate(self.flags) if flag == -1]
    
    def get_pruned(self) -> List[int]:
        """获取已被剪枝的节点索引"""
        return [self.candidate_indices[i] for i, flag in enumerate(self.flags) if flag == 2]
    
    def copy(self):
        """深拷贝"""
        new_flags = self.flags.copy()
        new_candidate_indices = self.candidate_indices.copy()
        new_instance = FlagVector(new_flags, new_candidate_indices)
        new_instance.score = self.score
        return new_instance

def branch_flag_vector(flag_vector: FlagVector, branch_index: int, branch_value: int) -> FlagVector:
    """
    分支标志向量：将指定位置的标志设置为指定值
    """
    new_flags = flag_vector.flags.copy()
    new_flags[branch_index] = branch_value
    return FlagVector(new_flags, flag_vector.candidate_indices)

def _hat_Q_y_from_context(alpha: float, ctx: "CoreContext"):
    """
    由 III-B 等价式构造 L(β)=1/2 β^T (C1 W) β + β^T[ -(C1 a + C2 y) ].
    这里 edt_max、epa_max 为你 context 里已有的归一化常数。
    """
    edt_max = max(ctx.edt_max, 1e-12)
    epa_max = max(ctx.epa_max, 1e-12)
    C1 = (1.0 - alpha) / edt_max
    C2 = alpha / epa_max
    hat_Q = C1 * ctx.W                   # PSD
    hat_y = -(C1 * ctx.a + C2 * ctx.y)   # 线性项
    return hat_Q, hat_y


def _build_node_polytope(flag_vec: "FlagVector", all_ids, k: int):
    """
    把分枝节点的 flag 向量转成: 必选/必排/未决 掩码 + 剩余配额 k_remain
    返回 (fix1_mask, fix0_mask, free_mask, k_remain)
    """
    n = len(all_ids)
    # 候选ID -> 位置
    pos_of = {cid: pos for pos, cid in enumerate(all_ids)}
    flags_by_pos = np.zeros(n, dtype=int)  # 默认0: 未决

    # 你的 FlagVector 里应有 candidate_indices 与 flags（-1/0/1/2）
    for p, cid in enumerate(flag_vec.candidate_indices):
        if cid in pos_of:
            flags_by_pos[pos_of[cid]] = flag_vec.flags[p]

    fix1 = (flags_by_pos == 1)
    fix0 = (flags_by_pos == -1) | (flags_by_pos == 2)
    free = (flags_by_pos == 0)
    k_remain = k - int(np.sum(fix1))
    return fix1, fix0, free, k_remain


def _grad_L(beta_full: np.ndarray, hat_Q: np.ndarray, hat_y: np.ndarray):
    """ ∇L(β) = hat_Q @ β + hat_y """
    return hat_Q @ beta_full + hat_y


def compute_parallel_tangent_lower_bound(i: int,
                                         flag_vector: "FlagVector",
                                         vehicles: list,
                                         k: int,
                                         alpha: float,
                                         rate: float,
                                         context: "CoreContext" = None,
                                         max_cuts: int = 25,
                                         tol: float = 1e-6) -> float:
    """
    平行切线/切平面法：在节点松弛多面体上构造支撑超平面并解 LP，得到**认证下界**。
    - 目标是“最小化 L”，因此返回的是 LB；若 LB >= best_L 可安全剪枝。
    """
    # 0) 上下文
    if context is None:
        context = build_core_context(i, vehicles, k, rate)

    all_ids = context.all_neighbor_list
    n = len(all_ids)
    hat_Q, hat_y = _hat_Q_y_from_context(alpha, context)

    # 1) 构造节点多面体（β ∈ [0,1]，sum β ≤ k_remain，且 fix1/ fix0）
    fix1, fix0, free, k_remain = _build_node_polytope(flag_vector, all_ids, k)
    if k_remain < 0:
        return float("+inf")  # 不可行，返回 +∞（最小化视角）

    free_idx = np.where(free)[0]
    n_free = free_idx.size

    # 特例：无未决变量 -> 唯一 β 已定，直接返回 L(β)
    if n_free == 0:
        beta_full = np.zeros(n, dtype=float)
        beta_full[fix1] = 1.0
        # fix0 默认为 0
        return compute_L(i, beta_full, alpha,
                         context.edt_max, context.epa_max,
                         context.W, context.y, context.a)

    def full_from_free(xf: np.ndarray) -> np.ndarray:
        bf = np.zeros(n, dtype=float)
        bf[fix1] = 1.0
        bf[free_idx] = xf
        return bf

    # 2) Kelley 切平面迭代：变量 [β_free, θ]，目标 min θ
    # 初始点：均匀摊配额（也可用可行解的放松版）
    x_free = np.full(n_free, min(1.0, k_remain / max(1, n_free)), dtype=float)

    # 线性约束: A_ub @ [β_free; θ] ≤ b_ub
    A_ub, b_ub = [], []

    # 2.1 cardinality: sum β_free ≤ k_remain
    row = np.zeros(n_free + 1); row[:n_free] = 1.0
    A_ub.append(row); b_ub.append(float(k_remain))

    lower_bound = -np.inf
    for _ in range(max_cuts):
        # 2.2 在当前点添加一条切平面: θ ≥ L(x) + ∇L(x)^T(β - x)
        beta_full = full_from_free(x_free)
        Lx = compute_L(i, beta_full, alpha,
                       context.edt_max, context.epa_max,
                       context.W, context.y, context.a)
        g_full = _grad_L(beta_full, hat_Q, hat_y)
        g_free = g_full[free_idx]

        # 写成线性不等式： -θ + g_free^T β_free ≤ -(Lx - g_free^T x_free)
        row = np.zeros(n_free + 1)
        row[:n_free] = g_free
        row[-1] = -1.0
        rhs = -(Lx - float(np.dot(g_free, x_free)))
        A_ub.append(row); b_ub.append(rhs)

        # 2.3 解 LP: min θ
        c = np.zeros(n_free + 1); c[-1] = 1.0
        bounds = [(0.0, 1.0)] * n_free + [(None, None)]  # β_box + θ 无界
        res = linprog(c, A_ub=np.asarray(A_ub), b_ub=np.asarray(b_ub),
                      bounds=bounds, method="highs")
        if not res.success:
            # 退化兜底：至少返回当前 L(x)（可行上界），但一般不会走到这
            return float(Lx)

        beta_free_star = res.x[:n_free]
        theta_star = float(res.x[-1])
        lower_bound = theta_star

        # 2.4 间隙检测：L(β*) - θ* ≤ tol 则“数值上紧”
        beta_full_star = full_from_free(beta_free_star)
        L_star = compute_L(i, beta_full_star, alpha,
                           context.edt_max, context.epa_max,
                           context.W, context.y, context.a)
        if L_star - lower_bound <= tol:
            break

        # 否则用新点继续切
        x_free = beta_free_star.copy()

    return float(lower_bound)


def IBBR_algorithm(i: int, vehicles: List['Point'], k: int, alpha: float, 
                   rate: float,
                   max_iterations: int = 1000,
                   context: Optional[CoreContext] = None
                   ) -> Tuple[List[int], float]:
    """
    IBBR算法：先计算下界剪枝，再用SFS提供候选可行解
    """
    # 1. 初始化候选邻居和上下文、优先队列
    all_nbr_idx, _ = get_useful_neighbors_3d(i, vehicles, return_indices=True)
    total_candidates = len(all_nbr_idx)
    if context is None:
        context = build_core_context(i, vehicles, k, rate)
    
    # 剪枝条件：总候选邻居个数 < k，直接返回所有候选
    if total_candidates < k:
        return all_nbr_idx, compute_L_for_set(i, set(all_nbr_idx), vehicles, alpha, rate, k, context)
    
    # 初始标志向量：所有节点未决定（flag=0）
    initial_flags = [0] * total_candidates
    initial_flag_vec = FlagVector(initial_flags, all_nbr_idx)
    
    # 2. 使用SFS算法计算初始解
    # print("使用SFS算法计算初始解...")
    initial_set, initial_L = SFS_algorithm_maximize_L(i, vehicles, k, alpha, rate, context=context)
    best_set = initial_set
    best_L = initial_L
    # print(f"SFS算法初始解: {best_set}, L值: {best_L}")   
    
    # 设置初始标志向量的score为初始L值（用于优先队列排序）
    initial_flag_vec.score = initial_L
    heap = [initial_flag_vec]
    
    iteration = 0
    pruned = 0  # 剪枝计数
    prune_reasons = {1: 0, 2: 0, 3: 0}  # 记录各剪枝条件触发次数

    # 3. 分支定界主循环
    while heap and iteration < max_iterations:
        iteration += 1
        current_flag = heapq.heappop(heap)  # 取出L值最小的分支（因为我们要最小化L）
        
        # 统计当前标志向量状态
        selected_count = sum(1 for f in current_flag.flags if f == 1)
        excluded_count = sum(1 for f in current_flag.flags if f == -1)
        cut_count = sum(1 for f in current_flag.flags if f == 2)

        undecided_count = total_candidates - selected_count - excluded_count-cut_count
        
        # 剪枝条件1：已选中数量 > k，不可能是可行解
        if selected_count > k:
            pruned += 1
            prune_reasons[1] += 1
            print(f"剪枝: 已选中数量 {selected_count} > k({k})")
            continue
        
        # 剪枝条件2：已选中 + 未决定数量 < k，无法选够k个
        remaining_possible = selected_count + undecided_count
        if remaining_possible < k:
            pruned += 1
            prune_reasons[2] += 1
            print(f"剪枝: 已选中 + 未决定数量 {remaining_possible} < k({k})")
            continue
        
        # 4. 检查是否已完成分支（无未决定节点）
        if undecided_count == 0:
            # 计算当前解的目标值，更新最优解
            current_set = current_flag.get_selected()
            if len(current_set) == k:  # 确保选择了k个节点
                current_L = compute_L_for_set(i, current_set, vehicles, alpha, rate,  k, context)
                if current_L < best_L:
                    best_L = current_L
                    best_set = current_set
            continue
        
        # 5. 选择一个未决定节点进行分支（优先选择影响大的节点）
        branch_idx = current_flag.candidate_indices.index(current_flag.get_undecided()[0])
        
        # 分支1：选中节点（flag=1）
        flag_selected = branch_flag_vector(current_flag, branch_idx, 1)
        selected_count_selected = sum(1 for f in flag_selected.flags if f == 1)
        
        branch1_added = False
        if selected_count_selected <= k:  # 剪枝条件1提前检查
            # 先计算分支的下界（使用平行切线法）
            print(f"分支1: 计算下界...")
            lower_bound = compute_parallel_tangent_lower_bound(
                i, flag_selected, vehicles, k, alpha, rate, context=context
            )
            
            # 如果下界比当前最优解大，则剪枝
            if lower_bound >= best_L:
                pruned += 1
                prune_reasons[3] += 1
                print(f"分支1剪枝：下界 {lower_bound:.6f} >= 当前最优值 {best_L:.6f}")
            else:
                # 下界有希望，使用SFS算法提供候选可行解
                print(f"分支1: 使用SFS算法计算候选可行解...")
                sfs_set, sfs_L = SFS_algorithm_maximize_L(
                    i, vehicles, k, alpha, rate, flag_selected, context=context
                )
                
                # 通过可行解与当前最优值的比较更新全局最优
                if sfs_L < best_L:
                    best_L = sfs_L
                    best_set = sfs_set
                    print(f"分支1更新最优解: L = {best_L:.6f}, 集合: {sorted(best_set)}")
                
                # 设置score用于优先队列排序（按L值排序，越小越好）
                flag_selected.score = sfs_L
                heapq.heappush(heap, flag_selected)
                branch1_added = True
        else:
            pruned += 1
            prune_reasons[1] += 1
            print(f"剪枝条件1：已选中数量 {selected_count_selected} > k({k})")
            
        # 分支2：排除节点（flag=-1）
        flag_excluded = branch_flag_vector(current_flag, branch_idx, -1)
        selected_count_excluded = sum(1 for f in flag_excluded.flags if f == 1)
        undecided_count_excluded = sum(1 for f in flag_excluded.flags if f == 0)
        remaining_possible_excluded = selected_count_excluded + undecided_count_excluded
        
        branch2_added = False
        if remaining_possible_excluded >= k:  # 剪枝条件2提前检查
            # 先计算分支的下界（使用平行切线法）
            print(f"分支2: 计算下界...")
            lower_bound = compute_parallel_tangent_lower_bound(
                i, flag_excluded, vehicles, k, alpha, rate, context=context
            )
            
            # 如果下界比当前最优解大，则剪枝
            if lower_bound >= best_L:
                pruned += 1
                prune_reasons[3] += 1
                print(f"分支2剪枝：下界 {lower_bound:.6f} >= 当前最优值 {best_L:.6f}")
            else:
                # 下界有希望，使用SFS算法提供候选可行解
                print(f"分支2: 使用SFS算法计算候选可行解...")
                sfs_set, sfs_L = SFS_algorithm_maximize_L(
                    i, vehicles, k, alpha, rate, flag_excluded, context=context
                )
                
                # 通过可行解与当前最优值的比较更新全局最优
                if sfs_L < best_L:
                    best_L = sfs_L
                    best_set = sfs_set
                    print(f"分支2更新最优解: L = {best_L:.6f}, 集合: {sorted(best_set)}")
                
                # 设置score用于优先队列排序
                flag_excluded.score = sfs_L
                heapq.heappush(heap, flag_excluded)
                branch2_added = True
        else:
            pruned += 1
            prune_reasons[2] += 1
            print(f"剪枝条件2：已选中 + 未决定数量 {remaining_possible_excluded} < k({k})")
        
        # 如果两个分支都被剪枝，将当前节点标记为已被剪枝
        if not branch1_added and not branch2_added:
            current_flag.flags[branch_idx] = 2  # 标记为已被剪枝
            print(f"节点{current_flag.candidate_indices[branch_idx]}的所有分支都被剪枝，标记为已被剪枝")
    
    # 函数结束前确保返回有效值
    print(f"IBBR算法完成：迭代{iteration}次，剪枝{pruned}个分支")
    print(f"剪枝原因分布：条件1={prune_reasons[1]}, 条件2={prune_reasons[2]}, 条件3={prune_reasons[3]}")
    print(f"最优解目标值：{best_L}，选中节点：{best_set}")
    
    if best_L == -np.inf:  # 如果没有找到任何可行解
        print("警告：未找到可行解，返回空集合和最小目标值")
        return [], -np.inf
    else:
        return list(best_set), best_L


import itertools


def print_relays_y_distances(i: int, relays: List[int], vehicles: List[Point]):
    """
    打印中继集合中每个节点与车辆 i 的 y 方向距离，以及距离之和。
    """
    if not relays:
        print("中继集合为空")
        return
    yi = vehicles[i].y
    distances = [(rid, vehicles[rid].y - yi) for rid in relays]
    detail = ", ".join([f"{rid}:{dy:.2f}m" for rid, dy in distances])
    total_dy = sum(dy for _, dy in distances)
    print(f"各中继与车辆{i}的y方向距离: {detail}")
    print(f"y方向距离之和: {total_dy:.2f}m")


# 示例使用
if __name__ == "__main__":
    # 设置参数
    i = 0  # 车辆索引
    k = 5  # 选择的邻居数量
    alpha = 0.9  # 混合参数
    rate = 60000000  # 传输速率
    target_id = 34  # 目标车辆索引
    
    # 预构建上下文，保证核心变量与 (i, k, rate) 一致且在整个算法中保持一致
    context = build_core_context(i, vehicles, k, rate)

    #print("=== 开始SFS算法最大化目标函数L ===")
    print(f"车辆索引: {i}")
    print(f"选择邻居数量: {k}")
    print(f"混合参数α: {alpha}")
    print(f"传输速率: {rate}")
    
    # # 运行SFS算法
    # optimal_neighbors, optimal_L = SFS_algorithm_maximize_L(
    #      i, vehicles, k, alpha, rate, lambda_param
    # )

    # print(f"\n=== 最终结果 ===")
    # print(f"最优邻居集合: {optimal_neighbors}")
    # print(f"最优目标函数值: {optimal_L:.6f}")

    print("\n=== 运行IBB-R算法 ===")
    optimal_relays, optimal_value = IBBR_algorithm(
      i, vehicles, k, alpha, rate, context=context,
    )
    
    print(f"最优中继索引: {optimal_relays}")
    print(f"最优目标函数值: {optimal_value:.6f}")
    print("IBBR中继与y方向距离：")
    print_relays_y_distances(i, optimal_relays, vehicles)

    




