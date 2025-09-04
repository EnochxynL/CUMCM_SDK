import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from mpl_toolkits.mplot3d import Axes3D

# 定义微分方程函数
def odefun(t, z):
    dzdt = np.zeros(5)
    dzdt[0] = z[1]
    dzdt[1] = -z[0] - z[2] - (3*z[1])**2 + (z[3])**3 + 6*z[4] + 2*t
    dzdt[2] = z[3]
    dzdt[3] = z[4]
    dzdt[4] = -z[4] - z[1] - np.exp(-z[0]) - t
    return dzdt

# 初始条件
z0 = [2, 4, -2, 7, 6]

# 创建图形和子图
fig = plt.figure(figsize=(15, 10))

# 第一个时间区间 [1, 2]
tspan1 = [1, 2]
sol1 = solve_ivp(odefun, tspan1, z0, method='RK45', dense_output=True)
t1 = np.linspace(tspan1[0], tspan1[1], 500)
z1 = sol1.sol(t1)

# 绘制时间序列
plt.subplot(2, 3, 1)
plt.plot(t1, z1.T)
plt.title('从1至2')
plt.grid(True)

# 绘制相平面图
plt.subplot(2, 3, 2)
plt.plot(z1[0], z1[2])
plt.xlabel('x')
plt.ylabel('y')
plt.title('从1至2的相平面曲线')
plt.grid(True)

# 绘制相空间图
ax = fig.add_subplot(2, 3, 3, projection='3d')
ax.plot(z1[0], z1[2], t1)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('t')
plt.title('从1至2的相空间曲线')
plt.grid(True)

# 第二个时间区间 [1, 4]
tspan2 = [1, 4]
sol2 = solve_ivp(odefun, tspan2, z0, method='RK45', dense_output=True)
t2 = np.linspace(tspan2[0], tspan2[1], 500)
z2 = sol2.sol(t2)

# 绘制时间序列
plt.subplot(2, 3, 4)
plt.plot(t2, z2.T)
plt.title('从1至4')
plt.grid(True)

# 绘制相平面图
plt.subplot(2, 3, 5)
plt.plot(z2[0], z2[2])
plt.xlabel('x')
plt.ylabel('y')
plt.title('从1至4的相平面曲线')
plt.grid(True)

# 绘制相空间图
ax = fig.add_subplot(2, 3, 6, projection='3d')
ax.plot(z2[0], z2[2], t2)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('t')
plt.title('从1至4的相空间曲线')
plt.grid(True)

plt.tight_layout()
plt.show()