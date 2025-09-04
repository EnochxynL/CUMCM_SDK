import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from mpl_toolkits.mplot3d import Axes3D

# 定义第一个 Rossler 系统
def rossler1(t, r):
    a = 0.2
    b = 0.2
    c = 5.7
    drdt = [-r[1]-r[2], r[0]+a*r[1], b+r[2]*(r[0]-c)]
    return drdt

# 定义第二个 Rossler 系统
def rossler2(t, r):
    a = 0.2
    b = 0.5
    c = 10
    drdt = [-r[1]-r[2], r[0]+a*r[1], b+r[2]*(r[0]-c)]
    return drdt

# 设置初始条件
r0 = [0.1, 0.1, 0.1]
tspan = [0, 100]

# 创建图形和子图
fig = plt.figure(figsize=(15, 10))

# 求解第一个 Rossler 系统
sol1 = solve_ivp(rossler1, tspan, r0, method='RK45', dense_output=True)
t1 = np.linspace(tspan[0], tspan[1], 10000)
r1 = sol1.sol(t1)

# 绘制第一个系统的变量随时间变化
plt.subplot(2, 3, 1)
plt.plot(t1, r1.T)
plt.grid(True)
plt.title('变量随时间变化')

# 绘制第一个系统的三维吸引子图
ax = fig.add_subplot(2, 3, 2, projection='3d')
ax.plot(r1[0], r1[1], r1[2])
ax.grid(True)
plt.title('Rössler 吸引子三维图')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')

# 绘制第一个系统的二维吸引子图
plt.subplot(2, 3, 3)
plt.plot(r1[0], r1[1])
plt.grid(True)
plt.title('Rössler 吸引子二维图')
plt.xlabel('x')
plt.ylabel('y')

# 求解第二个 Rossler 系统
sol2 = solve_ivp(rossler2, tspan, r0, method='RK45', dense_output=True)
t2 = np.linspace(tspan[0], tspan[1], 10000)
r2 = sol2.sol(t2)

# 绘制第二个系统的变量随时间变化
plt.subplot(2, 3, 4)
plt.plot(t2, r2.T)
plt.grid(True)
plt.title('变量随时间变化')

# 绘制第二个系统的三维吸引子图
ax = fig.add_subplot(2, 3, 5, projection='3d')
ax.plot(r2[0], r2[1], r2[2])
ax.grid(True)
plt.title('Rössler 吸引子三维图')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')

# 绘制第二个系统的二维吸引子图
plt.subplot(2, 3, 6)
plt.plot(r2[0], r2[1])
plt.grid(True)
plt.title('Rössler 吸引子二维图')
plt.xlabel('x')
plt.ylabel('y')

plt.tight_layout()
plt.show()