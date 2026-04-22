import numpy as np

"""omega設置"""
omega = 20 # real:20, sim:30
def LAE(dt, x):
    zeta = 1
    # omega = 20 #100 #60
    K1 = omega **2 #600 #4200 # 3700 #
    K2 = omega * zeta * 2 #30 #60 # 55 #與阻尼有關
    # K1 = 400 #4200 # 3700 #
    # K2 = 30 # 55 #與阻尼有關
    v = 0
    xe = x[0]
    ae = np.zeros((len(x)))
    ve = np.zeros((len(x)))
    for i in range(len(x)-1):
        ae[i+1] = K1*(x[i] - xe) - K2*v
        v += ae[i+1]*dt
        xe += v*dt
        ve[i+1] = v
    return x, ve, ae

# def LAE(dt, x):
#     dt = 1
#     K1 = 0.2**2 #4200 # 3700 #
#     K2 = 0.2*2*1 # 55 #與阻尼有關
#     v = 0
#     xe = x[0]
#     ae = np.zeros((len(x)))
#     for i in range(len(x)-1):
#         ae[i+1] = K1*(x[i] - xe) - K2*v
#         v += ae[i+1]*dt
#         xe += v*dt
#     return ae 

def LAE_online(dt, x):
    zeta = 1
    # omega = 20 #100 #60
    K1 = omega **2 #600 #4200 # 3700 #
    K2 = omega * zeta * 2 #30 #60 # 55 #與阻尼有關
    # K1 = 400 #1000 # 3700 # 500->600->800 越來越好，但越不平滑
    # K2 = 30 #30 # 55 #與阻尼有關
    ve = 0
    xe = 0
    # ae = np.zeros((len(x)))
    # for i in range(len(x)-1):
    ae = K1*(x - xe) - K2*ve
    ve += ae*dt
    xe += ve*dt
    return xe, ve, ae