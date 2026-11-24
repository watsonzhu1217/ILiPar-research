import math

def resource_idle_rate(P_i, M_i):#总资源空闲率（处理器空闲率，内存空闲率）
    S_i = 2 * P_i * M_i / (P_i + M_i)
    return S_i
'''
    def resource_idle_rate_with_redundancy(P_i, M_i, redundancy_factor):
    S_i = 2 * P_i * M_i / (P_i + M_i)
    return S_i * (1 - redundancy_factor)  # 预留一定的冗余空间
    #为提高鲁棒性，提高系统荣挫能力，预留冗余空间以应对潜在故障与突发任务
    '''

def availability_index(a, b, S_i, r_i,t_i):#可用性指数（总资源空闲率和模块重要性之间的平衡系数，总资源空闲率，模块重要性指数）
    U_i = (1 + math.pow(a, 2)+math.pow(b,2)) * S_i*t_i / r_i / (math.pow(a, 2) / r_i + S_i+math.pow(b,2)*t_i)
    return U_i
'''可用性指数部分 新增参数：任务重要性指数（动态变化，逐步提高）Ti 配以相应的平衡系数β（同α）
    可用性指数由总资源空闲率，模块重要性指数，任务重要性指数，三者共同决定
    Pi、Mi：[[P1,M1],[P2,M2]...[Pn,Mn]] Ti++; #单ECU n次循环检查资源状态
    另：{‘1’:[[P1,M1],[P2,M2]...[Pn,Mn]];'2':[[P1,M1],[P2,M2]...[Pn,Mn]];...;'m':...}; #n个ECU m次循环检查资源状态
'''

def calculation_rate(forward_size, total_size):#计算速率（前向传播规模，整体规模）
    c_j = forward_size / total_size
    return c_j

def occupation_index(c, c_j, m_ij):#第j个分支网络对第i个ECU的资源占用指标（计算速率和内存占用率之间的平衡系数，计算速率，第j个分支网络对第i个ECU的内存占用率）
    O_ij = (1 + math.pow(c, 2)) * c_j * m_ij / (math.pow(c, 2) * m_ij + c_j)
    return O_ij
'''
def judge_availability(U_i, O_ij):
    if U_i >= O_ij:
        print("Branch j can be install on ECU i.")
        return 1
    else:
        print("Branch j can not be install on ECU i.")
        return 0
'''

'''
    def judge_availability_with_latency(U_i, O_ij, latency, T_threshold):
    if U_i >= O_ij and latency <= T_threshold:
        print("Branch j can be installed on ECU i within latency limit.")
        return 1
    else:
        print("Branch j cannot be installed on ECU i due to latency or availability issues.")
        return 0
        #考虑任务响应时延
'''
'''
def whole_algorithm(P_i, M_i, a, r_i, forward_size, total_size, b, m_ij):
    S_i = resource_idle_rate(P_i, M_i)
    print("Resource idle rate: ", S_i)

    U_i = availability_index(a, S_i, r_i)
    print("Availability index: ", U_i)

    c_j = calculation_rate(forward_size, total_size)
    print("Calculation rate: ", c_j)

    O_ij = occupation_index(b, c_j, m_ij)
    print("Occupation index: ", O_ij)
    return judge_availability(U_i, O_ij)
'''
def whole(P_i, M_i, a, b, r_i, t_i, forward_size, total_size, c, m_ij):
    t_i=t_i
    S_i = resource_idle_rate(P_i, M_i)
    print("Resource idle rate: ", S_i)

    U_i = availability_index(a, b, S_i, r_i, t_i)
    print("Availability index: ", U_i)

    c_j = calculation_rate(forward_size, total_size)
    print("Calculation rate: ", c_j)

    O_ij = occupation_index(c, c_j, m_ij)
    print("Occupation index: ", O_ij)

    if U_i >= O_ij:
        print("Branch j can be install on ECU i.")
        return 1
    else:
        print("Branch j can not be install on ECU i.")
        print("target index improve.")
        t_i+=1
        return whole(P_i, M_i, a, b, r_i, t_i, forward_size, total_size, c, m_ij)

if __name__ == '__main__':
    processor_idle_rate = 0.6#处理器空闲率
    #memory_idle_rate = 0.5#内存空闲率
    memory_idle_rate = 0.4  # 内存空闲率
    alpha = 1
    risk_index = 4#模块重要性指数
    forward_size = 0.08
    total_size = 0.09
    #beta = 2
    beta=1
    gamma=2
    memory_ecu = 1
    memory_occupied_rate = total_size / memory_ecu
    target_index=4

    #whole_algorithm(processor_idle_rate, memory_idle_rate, alpha, risk_index, forward_size, total_size, beta, memory_occupied_rate)
    whole(processor_idle_rate, memory_idle_rate, alpha, beta, risk_index, target_index, forward_size, total_size, gamma,
                    memory_occupied_rate)