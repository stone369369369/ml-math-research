# 有限差分梯度检查与信赖域预测误差：截断—舍入权衡的理论与实验研究

**Finite-Difference Gradient Checking and Trust-Region Prediction Error: Theory and Experiments on the Truncation–Rounding Trade-off**

*第 6 讲研究报告（Taylor 展开 · 有限差分 · 局部近似误差）* · English manuscript: [paper.md](paper.md)

> 这是一项可复现的基础研究，目的是训练研究方法，不声称新颖的或经过同行评审的研究成果。所有数据都在本地用固定随机种子生成，不需要下载数据或使用 GPU。

## 摘要（Abstract）

梯度检查和信赖域方法依赖同一个数学对象：函数在一点附近的 Taylor 模型，以及这个模型的误差。本研究从 Taylor 定理出发，推导三种有限差分的截断误差、在 IEEE 浮点模型下的总误差界和最优步长；证明二次模型的预测误差满足 $|E_2(p)|\le L\lVert p\rVert^3/6$，并由 Cauchy 下降条件推出信赖域比值满足 $|1-\rho| = O(\Delta^2)$。

实验部分有四项。

- **差分误差的阶：** 在 float64 下，前向差分和中心差分误差的经验阶分别为 1.006 和 2.000。理论误差界比实测值保守 4–35 倍。
- **ReLU 网络的梯度检查：** 300 个随机初始化的两层 MLP 中，只要某个预激活与折点的距离小于步长 $h$，梯度检查就 100% 失败；同样设置下 tanh 网络 0% 失败。
- **二次模型与信赖域比值：** 在 Rosenbrock 函数上，二次模型预测误差的经验阶为 3.000，$|1-\rho|$ 的经验阶为 2.005。
- **子问题求解方式：** 信赖域法用精确子问题求解需要 25 次迭代，只用 Cauchy 点需要 19 490 次，尽管后者的 $\rho$ 中位数为 1.000。

所有解析公式都由 PyTorch 自动微分独立验证（23/23 项通过）。

## 研究问题（Research Questions）

- **RQ1** 有限差分误差的理论阶和最优步长公式，在 float64 与 float32 下能多准确地预测实测误差？
- **RQ2** 梯度检查在什么条件下会出现"假失败"，也就是梯度正确但检查不通过？不光滑激活函数的折点起什么作用？
- **RQ3** 二次模型的预测误差和信赖域比值 $\rho$，是否符合 $O(\lVert p\rVert^3)$ 与 $O(\Delta^2)$ 的理论速率？
- **RQ4** "$\rho\approx1$"能否作为优化步质量的指标？

## 主要贡献（Contributions）

1. **完整的误差推导：** 给出三种差分从截断误差到总误差、再到最优步长的完整推导和证明（定理 1–4），包括二阶差分的 $h^\star=(48uF/M_4)^{1/4}$。
2. **积分余项恒等式：** 证明二次模型预测误差的积分余项恒等式 (5.10)，并用 autograd Hessian 结合 Gauss–Legendre 积分做数值验证，相对误差为 $2\times10^{-15}$。
3. **ReLU 梯度检查失效的定量刻画：** 折点落在扰动范围内时，检查 100% 失败；同时指出 $\min|A|<h$ 只是近似判据，更准确的判据应为 $|A|<h|x_{ij}|$。
4. **反例：** 给出"$\rho\approx1$ 不代表步长好"的数值反例，Cauchy 点方法的迭代次数是精确子问题方法的 780 倍。

## 复现（Reproduce）

在仓库根目录运行（Python 3.11+）：

```bash
python -m pip install -r requirements.txt
cd statistics/taylor_finite_difference/code
python worked_examples.py      # 第 6 节全部例题数值
python verify_torch.py         # 第 8 节 PyTorch 验证（23/23 PASS）
python experiments.py          # 第 9 节实验，生成 ../figures 与 ../results.json
cd ../../..
python -m unittest discover -s statistics/taylor_finite_difference/code -v   # 14 项单元测试
```

```
statistics/taylor_finite_difference/
├── README.md                 ← 本研究报告（中文，十段式标准）
├── paper.md                  ← 英文学术稿
├── results.json              ← 全部实验数值
├── verify_torch_output.txt   ← PyTorch 验证完整输出
├── figures/                  ← 4 张实验图
└── code/
    ├── taylor_fd.py          ← NumPy 参考实现（函数标注公式编号）
    ├── worked_examples.py
    ├── verify_torch.py
    ├── experiments.py
    └── test_study.py         ← 每个定理对应一项单元测试
```

---

## 1. Mathematical Definition 数学定义

**定义 1.1（一维 Taylor 多项式）** 设 $f \in C^{n+1}$ 在包含 $x$ 与 $x+h$ 的区间上，$f$ 在 $x$ 处的 $n$ 阶 Taylor 多项式为

$$
T_n(h) = \sum_{k=0}^{n} \frac{f^{(k)}(x)}{k!} h^k. \tag{1.1}
$$

**定义 1.2（余项）** $R_n(h) = f(x+h) - T_n(h)$。若 $M_{n+1} = \max_{\xi} |f^{(n+1)}(\xi)|$，则（定理 1 证明）

$$
R_n(h) = \frac{f^{(n+1)}(\xi)}{(n+1)!} h^{n+1}, \qquad |R_n(h)| \le \frac{M_{n+1}\,|h|^{n+1}}{(n+1)!}. \tag{1.2}
$$

**定义 1.3（多元二阶 Taylor 展开）** 设 $f:\mathbb{R}^d \to \mathbb{R}$ 二阶连续可微，

$$
f(x+p) = f(x) + \nabla f(x)^\top p + \tfrac12\, p^\top \nabla^2 f(x)\, p + o(\lVert p\rVert^2). \tag{1.3}
$$

**定义 1.4（有限差分算子）**

$$
D_h^{+} f(x) = \frac{f(x+h) - f(x)}{h} \quad\text{（前向差分）} \tag{1.4}
$$

$$
D_h^{0} f(x) = \frac{f(x+h) - f(x-h)}{2h} \quad\text{（中心差分）} \tag{1.5}
$$

$$
D_h^{2} f(x) = \frac{f(x+h) - 2f(x) + f(x-h)}{h^2} \quad\text{（二阶中心差分，近似 } f''\text{）} \tag{1.6}
$$

**定义 1.5（局部近似误差）** 对局部模型 $m_k$（$k=1$ 线性，$k=2$ 二次），其在步长 $p$ 处的**预测误差**为

$$
E_k(p) = f(x+p) - m_k(p). \tag{1.7}
$$

**定义 1.6（数值梯度与数值 Hessian）** 设 $e_i$ 为第 $i$ 个标准基向量：

$$
[g_{\text{num}}]_i = \frac{f(x + h e_i) - f(x - h e_i)}{2h}, \quad i = 1,\dots,d \tag{1.8}
$$

$$
[H_{\text{num}}]_{:,i} = \frac{\nabla f(x + h e_i) - \nabla f(x - h e_i)}{2h}, \qquad H_{\text{num}} \leftarrow \tfrac12 (H_{\text{num}} + H_{\text{num}}^\top). \tag{1.9}
$$

**定义 1.7（梯度检查的相对误差）**

$$
r(a, b) = \frac{\lVert a - b\rVert_2}{\max\big(\lVert a\rVert_2 + \lVert b\rVert_2,\ \tau\big)}, \quad \tau = 10^{-300}. \tag{1.10}
$$

**定义 1.8（线性模型、二次模型）** 记 $g = \nabla f(x)$，$B$ 为对称矩阵（取 $B=\nabla^2 f(x)$ 时为 Newton 模型）：

$$
m_1(p) = f(x) + g^\top p \tag{1.11}
$$

$$
m_2(p) = f(x) + g^\top p + \tfrac12\, p^\top B\, p \tag{1.12}
$$

**定义 1.9（信赖域子问题）** 给定半径 $\Delta > 0$：

$$
p^\star = \arg\min_{\lVert p\rVert \le \Delta} m_2(p). \tag{1.13}
$$

**定义 1.10（信赖域比值）** 实际下降（actual reduction）与预测下降（predicted reduction）之比：

$$
\rho = \frac{\text{ared}}{\text{pred}} = \frac{f(x) - f(x+p)}{m_2(0) - m_2(p)}. \tag{1.14}
$$

**定义 1.11（浮点误差模型）** IEEE 浮点运算满足 $\mathrm{fl}(a) = a(1+\delta)$，$|\delta| \le u$，其中单位舍入误差

$$
u_{64} = 2^{-53} \approx 1.11\times10^{-16}, \qquad u_{32} = 2^{-24} \approx 5.96\times10^{-8}. \tag{1.15}
$$

---

## 2. Symbol Explanation 符号说明

| 符号 | 含义 | 维度 / 取值 |
|---|---|---|
| $x$ | 展开点（当前参数） | $\mathbb{R}$ 或 $\mathbb{R}^d$ |
| $h$ | 有限差分步长 | 标量，$h>0$ |
| $p$ | 位移 / 优化步 | $\mathbb{R}^d$ |
| $f^{(k)}(x)$ | $f$ 的 $k$ 阶导数 | 标量 |
| $T_n,\ R_n$ | $n$ 阶 Taylor 多项式及其余项 | 标量 |
| $M_k$ | $\max \lvert f^{(k)} \rvert$，在相关区间上 | $\ge 0$ |
| $\xi$ | 中值定理给出的某个中间点 | 位于 $x$ 与 $x+h$ 之间 |
| $g = \nabla f(x)$ | 梯度 | $\mathbb{R}^d$ |
| $H = \nabla^2 f(x)$ | Hessian 矩阵 | $\mathbb{R}^{d\times d}$，对称 |
| $B$ | 二次模型中的曲率矩阵（Hessian 或其近似） | $\mathbb{R}^{d\times d}$，对称 |
| $L$ | Hessian 的 Lipschitz 常数：$\lVert H(y)-H(z)\rVert \le L\lVert y-z\rVert$ | $\ge 0$ |
| $D_h^+, D_h^0, D_h^2$ | 前向、中心、二阶中心差分算子 | 作用于函数 |
| $e_i$ | 第 $i$ 个标准基向量 | $\mathbb{R}^d$ |
| $g_{\text{num}},\ H_{\text{num}}$ | 数值梯度、数值 Hessian | $\mathbb{R}^d$，$\mathbb{R}^{d\times d}$ |
| $r(a,b)$ | 相对误差 | $[0, 1]$ |
| $m_1, m_2$ | 线性、二次局部模型 | 标量函数 |
| $E_k(p)$ | 局部模型的预测误差 | 标量 |
| $\Delta$ | 信赖域半径 | $\Delta>0$ |
| $\rho$ | 实际下降 / 预测下降 | 实数，理想值 1 |
| $\text{ared},\ \text{pred}$ | actual / predicted reduction | 实数 |
| $u$ | 单位舍入误差（unit roundoff） | $2^{-53}$（float64） |
| $F$ | 在 $x$ 附近 $\lvert f\rvert$ 的上界（舍入误差的尺度） | $>0$ |
| $\sigma(z)$ | sigmoid $1/(1+e^{-z})$ | $(0,1)$ |
| $\theta$ | 模型参数（展平后） | $\mathbb{R}^P$ |
| $p_C$ | Cauchy 点（沿负梯度在信赖域内的模型最优点） | $\mathbb{R}^d$ |

---

## 3. Step-by-Step Derivation 逐步推导

### 3.1 前向差分的截断误差

**第 1 步**：对 $f(x+h)$ 用 $n=1$ 的 Taylor 展开和 Lagrange 余项 (1.2)：

$$
f(x+h) = f(x) + h f'(x) + \frac{h^2}{2} f''(\xi), \quad \xi \in (x, x+h). \tag{3.1}
$$

**第 2 步**：移项并除以 $h$：

$$
\frac{f(x+h) - f(x)}{h} = f'(x) + \frac{h}{2} f''(\xi). \tag{3.2}
$$

**第 3 步**：左边就是 $D_h^+ f(x)$，所以

$$
D_h^{+} f(x) - f'(x) = \frac{h}{2} f''(\xi) = O(h). \tag{3.3}
$$

### 3.2 中心差分的截断误差

**第 1 步**：分别展开 $f(x+h)$ 和 $f(x-h)$ 到三阶：

$$
f(x\pm h) = f(x) \pm h f'(x) + \frac{h^2}{2} f''(x) \pm \frac{h^3}{6} f'''(\xi_\pm). \tag{3.4}
$$

**第 2 步**：两式相减时，偶数次项 $f(x)$ 和 $\frac{h^2}{2}f''(x)$ **相互抵消**：

$$
f(x+h) - f(x-h) = 2h f'(x) + \frac{h^3}{6}\big(f'''(\xi_+) + f'''(\xi_-)\big).
$$

**第 3 步**：除以 $2h$。由于 $f'''$ 连续，介值定理保证存在 $\xi$ 使 $f'''(\xi) = \tfrac12(f'''(\xi_+)+f'''(\xi_-))$：

$$
D_h^{0} f(x) - f'(x) = \frac{h^2}{6} f'''(\xi) = O(h^2). \tag{3.5}
$$

### 3.3 二阶差分的截断误差

**第 1 步**：展开到四阶：

$$
f(x\pm h) = f(x) \pm h f' + \frac{h^2}{2} f'' \pm \frac{h^3}{6} f''' + \frac{h^4}{24} f''''(\eta_\pm). \tag{3.6}
$$

**第 2 步**：两式相加，奇数次项相消：$f(x+h)+f(x-h) = 2f + h^2 f'' + \frac{h^4}{24}(f''''(\eta_+)+f''''(\eta_-))$。

**第 3 步**：减去 $2f(x)$，除以 $h^2$，再用一次介值定理：

$$
D_h^{2} f(x) - f''(x) = \frac{h^2}{12} f''''(\eta) = O(h^2). \tag{3.7}
$$

### 3.4 舍入误差与总误差：为什么 $h$ 不能太小

**第 1 步（舍入模型）**：计算机得到的是 $\hat f(x\pm h) = f(x\pm h)(1+\delta_\pm)$，$|\delta_\pm|\le u$。前向差分分子的误差为

$$
\big|\hat f(x+h) - \hat f(x) - (f(x+h) - f(x))\big| \le |\delta_1 f(x+h)| + |\delta_0 f(x)| \le 2uF. \tag{3.8}
$$

**第 2 步（总误差）**：除以 $h$ 后舍入误差被**放大**成 $2uF/h$。再加上截断误差 (3.3)：

$$
E^{+}(h) \le \underbrace{\frac{M_2 h}{2}}_{\text{截断}} + \underbrace{\frac{2uF}{h}}_{\text{舍入}}. \tag{3.9}
$$

**第 3 步（求最优步长）**：令 $\phi(h) = ah + b/h$，$a = M_2/2$，$b = 2uF$。由 $\phi'(h) = a - b/h^2 = 0$ 得 $h^\star = \sqrt{b/a}$，且 $\phi(h^\star) = 2\sqrt{ab}$：

$$
h^\star_{+} = 2\sqrt{\frac{uF}{M_2}}, \qquad E^\star_{+} = 2\sqrt{uFM_2} = O(u^{1/2}). \tag{3.10}
$$

**第 4 步（中心差分）**：分子舍入误差仍不超过 $2uF$，除以 $2h$ 后为 $uF/h$：

$$
\text{舍入项} \le \frac{uF}{h} \tag{3.11}
$$

$$
E^{0}(h) \le \frac{M_3 h^2}{6} + \frac{uF}{h}. \tag{3.12}
$$

**第 5 步**：令 $\phi(h) = ah^2 + b/h$，$a = M_3/6$，$b = uF$。由 $\phi' = 2ah - b/h^2 = 0$ 得 $h^3 = b/(2a)$，代回得 $b/h = 2ah^2$，所以 $\phi^\star = 3ah^2$：

$$
h^\star_{0} = \left(\frac{3uF}{M_3}\right)^{1/3}, \qquad E^\star_{0} = \frac{M_3}{2}(h^\star_0)^2 = O(u^{2/3}). \tag{3.13}
$$

**第 6 步（二阶差分）**：分子有三项，舍入误差 $\le 4uF$，除以 $h^2$。$\phi(h) = \frac{M_4}{12}h^2 + \frac{4uF}{h^2}$，$\phi'=0 \Rightarrow h^4 = 48uF/M_4$：

$$
h^\star_{2} = \left(\frac{48uF}{M_4}\right)^{1/4}, \qquad E^\star_2 = 2\sqrt{\frac{M_4 uF}{3}} = O(u^{1/2}). \tag{3.14}
$$

> **结论**：在 float64 下，前向差分最多只能得到约 8 位有效数字，中心差分约 10–11 位，二阶差分约 8 位。步长过小反而会让误差**增大**，因为舍入误差项按 $1/h$ 或 $1/h^2$ 增长。

### 3.5 梯度检查的误差

对每个坐标分别应用 (3.5)，再加上舍入项 (3.11)：

$$
\big|[g_{\text{num}}]_i - \partial_i f(x)\big| \le \frac{M_3^{(i)} h^2}{6} + \frac{uF}{h}
\ \Longrightarrow\
\lVert g_{\text{num}} - \nabla f\rVert_2 \le \sqrt d\left(\frac{M_3 h^2}{6} + \frac{uF}{h}\right). \tag{3.15}
$$

其中 $M_3 = \max_i M_3^{(i)}$。因此梯度检查合理的步长是 $h \approx 10^{-5}$（float64），相对误差的预期量级约为 $10^{-10}$。代价是 $2d$ 次函数求值。

### 3.6 多元 Taylor 展开：化为一元问题

**第 1 步**：固定方向 $p$，定义 $\varphi(t) = f(x + tp)$，$t \in [0,1]$。

**第 2 步**：由链式法则，

$$
\varphi'(t) = \nabla f(x+tp)^\top p, \qquad \varphi''(t) = p^\top \nabla^2 f(x+tp)\, p. \tag{3.16}
$$

**第 3 步**：对 $\varphi$ 在 $t=0$ 处做一元展开，取 $h=1$：

$$
f(x+p) = \varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(0) + R_2 = m_2(p)\big|_{B=\nabla^2 f(x)} + R_2. \tag{3.17}
$$

所以线性模型的误差是 $O(\lVert p\rVert^2)$，二次模型的误差是 $O(\lVert p\rVert^3)$（定理 5 给出精确的界）。

### 3.7 信赖域比值与预测误差的关系

**第 1 步**：由 ared $= f(x) - f(x+p)$、pred $= m_2(0) - m_2(p) = f(x) - m_2(p)$ 得

$$
\text{ared} - \text{pred} = m_2(p) - f(x+p) = -E_2(p). \tag{3.18}
$$

**第 2 步**：两边除以 pred：

$$
\rho - 1 = -\frac{E_2(p)}{\text{pred}}. \tag{3.19}
$$

所以 $\rho$ 衡量的正是**相对预测误差**：$\rho \approx 1$ 表示模型可信，可以扩大 $\Delta$；$\rho$ 很小或为负表示模型不可信，应缩小 $\Delta$。

**第 3 步（Cauchy 点）**：沿 $-g$ 方向在球内最小化 $m_2$。令 $p = -\alpha g$，$0 \le \alpha \le \Delta/\lVert g\rVert$，则 $m_2(0) - m_2(-\alpha g) = \alpha\lVert g\rVert^2 - \frac12\alpha^2 g^\top B g$。这是 $\alpha$ 的一元二次函数，最优解为

$$
p_C = -\tau \frac{\Delta}{\lVert g\rVert} g, \qquad
\tau = \begin{cases} 1, & g^\top B g \le 0 \\[2pt] \min\!\Big(\dfrac{\lVert g\rVert^3}{\Delta\, g^\top B g},\ 1\Big), & g^\top B g > 0. \end{cases} \tag{3.20}
$$

---

## 4. Intermediate Calculations 中间计算

### 4.1 $f(x)=e^x$ 在 $x=0$ 处的差分误差（精确级数）

$f^{(k)}(0)=1$ 对所有 $k$ 成立，因此可以写出差分公式的完整级数：

$$
D_h^+ = \frac{e^h - 1}{h} = 1 + \frac{h}{2} + \frac{h^2}{6} + \frac{h^3}{24} + \cdots \tag{4.1}
$$

$$
D_h^0 = \frac{e^h - e^{-h}}{2h} = \frac{\sinh h}{h} = 1 + \frac{h^2}{6} + \frac{h^4}{120} + \cdots \tag{4.2}
$$

$$
D_h^2 = \frac{e^h - 2 + e^{-h}}{h^2} = \frac{2(\cosh h - 1)}{h^2} = 1 + \frac{h^2}{12} + \frac{h^4}{360} + \cdots \tag{4.3}
$$

代入 $h = 0.1$：

| 差分 | 级数逐项相加 | 误差 |
|---|---|---|
| 前向 | $0.05 + 0.0016667 + 0.0000417 + 0.0000008$ | $0.0517092$ |
| 中心 | $0.0016667 + 0.0000008$ | $0.0016675$ |
| 二阶 | $0.00083333 + 0.00000028$ | $0.00083361$ |

这三个值与 6.1.2 节程序实测的 $5.170918\times10^{-2}$、$1.667500\times10^{-3}$、$8.336112\times10^{-4}$ 完全一致。

### 4.2 最优步长的数值代入（$f = e^x$，$x = 1$）

此时 $F = M_2 = M_3 = M_4 = e \approx 2.71828$。float64 下 $u = 1.1102\times10^{-16}$，$uF = 3.0179\times10^{-16}$：

$$
h^\star_+ = 2\sqrt{\frac{3.0179\times10^{-16}}{2.71828}} = 2\sqrt{1.1102\times10^{-16}} = 2 \times 1.0537\times10^{-8} = 2.107\times10^{-8} \tag{4.4}
$$

$$
h^\star_0 = (3 \times 1.1102\times10^{-16})^{1/3} = (3.3307\times10^{-16})^{1/3} = 6.932\times10^{-6} \tag{4.5}
$$

$$
h^\star_2 = (48 \times 1.1102\times10^{-16})^{1/4} = (5.329\times10^{-15})^{1/4} = 2.702\times10^{-4}.
$$

### 4.3 Logistic 回归的导数

单样本损失为 $\ell(z) = \log(1+e^z) - yz$，其中 $z = x^\top\theta$，$y\in\{0,1\}$。$n$ 个样本时：

$$
L(\theta) = \frac1n \sum_{i=1}^n \big[\log(1+e^{z_i}) - y_i z_i\big], \quad z = X\theta. \tag{4.6}
$$

逐阶求导：

- $\ell'(z) = \dfrac{e^z}{1+e^z} - y = \sigma(z) - y$
- $\ell''(z) = \sigma'(z) = \sigma(z)(1-\sigma(z))$
- $\ell'''(z) = \sigma(1-\sigma)(1-2\sigma)$（对 $\sigma - \sigma^2$ 求导：$\sigma' - 2\sigma\sigma' = \sigma'(1-2\sigma)$）

链式法则 $\partial z_i/\partial\theta = x_i$ 给出：

$$
\nabla L = \frac1n X^\top(\sigma(z) - y) \tag{4.7}
$$

$$
\nabla^2 L = \frac1n X^\top \operatorname{diag}\big(\sigma(z)\odot(1-\sigma(z))\big) X \tag{4.8}
$$

沿坐标 $e_j$ 扰动时 $z$ 的变化量为 $h x_j$，所以由 (3.5) 得单样本梯度检查的截断误差：

$$
[g_{\text{num}}]_j - \partial_j L \approx \frac{x_j^3\, \ell'''(z)\, h^2}{6}. \tag{4.9}
$$

### 4.4 单个 tanh 神经元

$$
L(w) = \tfrac12\big(\tanh(wx) - t\big)^2 \tag{4.10}
$$

令 $y = \tanh(wx)$，由 $\tanh' = 1 - \tanh^2$：

$$
\frac{dL}{dw} = (y - t)\cdot(1 - y^2)\cdot x. \tag{4.11}
$$

### 4.5 两层 MLP 的前向与反向传播

前向（$n$ 个样本，$\phi$ 为 tanh 或 ReLU）：

$$
A_1 = XW_1 + b_1,\quad H_1 = \phi(A_1),\quad Z = H_1W_2 + b_2,\quad P = \operatorname{softmax}(Z),\quad L = -\frac1n\sum_i \log P_{i,y_i}. \tag{4.12}
$$

反向（$Y$ 为 one-hot 矩阵）：

$$
\begin{aligned}
\frac{\partial L}{\partial Z} &= \frac1n(P - Y), &
\frac{\partial L}{\partial W_2} &= H_1^\top \frac{\partial L}{\partial Z}, &
\frac{\partial L}{\partial b_2} &= \mathbf 1^\top \frac{\partial L}{\partial Z},\\
\frac{\partial L}{\partial A_1} &= \Big(\frac{\partial L}{\partial Z} W_2^\top\Big) \odot \phi'(A_1), &
\frac{\partial L}{\partial W_1} &= X^\top \frac{\partial L}{\partial A_1}, &
\frac{\partial L}{\partial b_1} &= \mathbf 1^\top \frac{\partial L}{\partial A_1}.
\end{aligned} \tag{4.13}
$$

其中 $\phi'(A) = 1 - \tanh^2(A)$ 或 $\mathbb 1[A>0]$。**ReLU 在 $A=0$ 处不可导**，有限差分跨过这个点时 Taylor 展开的前提就不成立了，见实验 E2。

---

## 5. Mathematical Proof 数学证明

### 定理 1（带积分余项与 Lagrange 余项的 Taylor 定理）

设 $f \in C^{n+1}[x, x+h]$，$h>0$，则

$$
R_n(h) = \frac{1}{n!}\int_0^h (h-s)^n f^{(n+1)}(x+s)\, ds = \frac{f^{(n+1)}(\xi)}{(n+1)!} h^{n+1}, \quad \xi\in(x,x+h). \tag{5.1}
$$

**证明**（对 $n$ 归纳）。

*基础情形* $n=0$：由微积分基本定理，$f(x+h) - f(x) = \int_0^h f'(x+s)\,ds$。

*归纳步*：设积分形式对 $n$ 成立。在 $R_n$ 中分部积分，取 $U = f^{(n+1)}(x+s)$、$dV = \frac{(h-s)^n}{n!}ds$，于是 $V = -\frac{(h-s)^{n+1}}{(n+1)!}$：

$$
R_n(h) = \Big[-\frac{(h-s)^{n+1}}{(n+1)!} f^{(n+1)}(x+s)\Big]_0^h + \int_0^h \frac{(h-s)^{n+1}}{(n+1)!} f^{(n+2)}(x+s)\,ds
= \frac{h^{n+1}}{(n+1)!}f^{(n+1)}(x) + R_{n+1}(h).
$$

所以 $R_{n+1} = R_n - \frac{f^{(n+1)}(x)}{(n+1)!}h^{n+1}$，正是 $T_{n+1}$ 比 $T_n$ 多出的那一项。积分形式对 $n+1$ 成立。

*Lagrange 形式*：权函数 $w(s) = (h-s)^n \ge 0$ 在 $[0,h]$ 上不变号，由积分第一中值定理，存在 $\xi$ 使

$$
R_n = \frac{f^{(n+1)}(\xi)}{n!}\int_0^h (h-s)^n ds = \frac{f^{(n+1)}(\xi)}{n!}\cdot\frac{h^{n+1}}{n+1}.
$$

$h<0$ 的情形对 $\tilde f(s) = f(-s)$ 应用同样的论证即可。 $\blacksquare$

### 定理 2（有限差分的截断误差）

若 $f$ 足够光滑，则

$$
|D_h^+f - f'| \le \frac{M_2}{2}h,\qquad |D_h^0 f - f'| \le \frac{M_3}{6}h^2,\qquad |D_h^2 f - f''| \le \frac{M_4}{12}h^2. \tag{5.2}
$$

**证明**：分别是 (3.3)、(3.5)、(3.7) 的直接推论，对其中的 $|f^{(k)}(\xi)|$ 取上界 $M_k$ 即可。中心差分中用介值定理合并两个余项的步骤在 §3.2 第 3 步已经给出。 $\blacksquare$

### 定理 3（总误差界与最优步长）

在浮点模型 (1.15) 下，假设 $\hat f$ 的相对误差不超过 $u$，且 $x\pm h$ 可以精确表示，则 (3.9)、(3.12)、(3.14) 成立。使总误差界最小的步长分别为 $h^\star \propto u^{1/2}, u^{1/3}, u^{1/4}$，对应最小误差 $\propto u^{1/2}, u^{2/3}, u^{1/2}$。

**证明**：舍入部分由三角不等式得到（§3.4 第 1 步）。截断部分由定理 2 给出，两者相加。最小化时，$\phi(h) = ah^\alpha + bh^{-\beta}$（$a,b>0$）在 $(0,\infty)$ 上严格凸：$\phi''>0$。所以唯一驻点 $\phi'(h)=0$ 就是全局最小点，具体代数见 §3.4 第 3、5、6 步。各最优误差的阶：

- 前向：$\sqrt{ab}\propto\sqrt{u}$
- 中心：$h^{\star2}\propto u^{2/3}$
- 二阶：$\sqrt{ab}\propto\sqrt u$

$\blacksquare$

### 定理 4（梯度检查误差界）

若每个 $\partial_i^3 f$ 在线段上有界于 $M_3$，则 (3.15) 成立。特别地，当 $\lVert\nabla f\rVert$ 不太小时，

$$
r(g_{\text{num}}, \nabla f) \le \frac{\lVert g_{\text{num}} - \nabla f\rVert}{\lVert\nabla f\rVert} \le \frac{\sqrt d}{\lVert\nabla f\rVert}\left(\frac{M_3 h^2}{6} + \frac{uF}{h}\right). \tag{5.3}
$$

**证明**：对每个坐标 $i$，函数 $s\mapsto f(x+se_i)$ 是一元函数，对它应用定理 2 和定理 3，得到 $|[g_{\text{num}}]_i - \partial_i f| \le \varepsilon := M_3h^2/6 + uF/h$。于是 $\lVert\cdot\rVert_2 \le \sqrt{d\,\varepsilon^2} = \sqrt d\,\varepsilon$。最后由 $\lVert a\rVert+\lVert b\rVert \ge \lVert a\rVert$ 得到 $r \le \lVert a-b\rVert/\lVert a\rVert$。 $\blacksquare$

> **推论**：如果梯度检查的 $r$ 远大于 (5.3) 的右边（比如在 float64 下 $r > 10^{-6}$），那么要么解析梯度写错了，要么 $f$ 在 $[x-h, x+h]$ 上**不满足光滑性假设**（例如 ReLU 的折点）。

### 定理 5（二次模型的预测误差）

设 $\nabla^2 f$ 在线段 $[x, x+p]$ 上 $L$-Lipschitz，$B$ 对称，则有积分恒等式

$$
f(x+p) - m_2(p)\big|_{B=\nabla^2 f(x)} = \int_0^1 (1-t)\; p^\top\big[\nabla^2 f(x+tp) - \nabla^2 f(x)\big]p\; dt, \tag{5.10}
$$

以及误差界

$$
|E_2(p)| \le \tfrac12\lVert\nabla^2 f(x) - B\rVert\,\lVert p\rVert^2 + \frac{L}{6}\lVert p\rVert^3, \qquad |E_1(p)| \le \frac{M}{2}\lVert p\rVert^2, \tag{5.11}
$$

其中 $M = \sup_{t\in[0,1]}\lVert\nabla^2 f(x+tp)\rVert$。

**证明**：

1. 对 $\varphi(t) = f(x+tp)$ 用定理 1 的积分形式（$n=1$，$h=1$）：$\varphi(1) = \varphi(0) + \varphi'(0) + \int_0^1(1-t)\varphi''(t)\,dt$。
2. 由 $\int_0^1(1-t)\,dt = \tfrac12$ 得 $\tfrac12\varphi''(0) = \int_0^1(1-t)\varphi''(0)\,dt$。
3. 用第 1 步的式子减去 $\varphi(0)+\varphi'(0)+\tfrac12\varphi''(0)$，再代入 (3.16)，即得 (5.10)。
4. 估计被积函数：$|p^\top[\nabla^2f(x+tp)-\nabla^2f(x)]p| \le \lVert\nabla^2f(x+tp)-\nabla^2f(x)\rVert\,\lVert p\rVert^2 \le Lt\lVert p\rVert^3$。
5. 由 $\int_0^1(1-t)t\,dt = \tfrac12-\tfrac13 = \tfrac16$，得 $|E_2| \le \frac L6\lVert p\rVert^3$（对应 $B=\nabla^2 f(x)$ 的情形）。
6. 若 $B\ne\nabla^2 f(x)$，则额外产生一项 $\tfrac12 p^\top(\nabla^2 f(x) - B)p$，其绝对值不超过 $\tfrac12\lVert\nabla^2f(x)-B\rVert\lVert p\rVert^2$。
7. 对 $E_1$：$E_1(p) = \int_0^1(1-t)\varphi''(t)\,dt$，由 $|\varphi''|\le M\lVert p\rVert^2$ 得 $|E_1| \le \frac M2\lVert p\rVert^2$。 $\blacksquare$

### 定理 6（Cauchy 点的充分下降）

对任意对称 $B$、$g\ne0$，Cauchy 点 (3.20) 满足

$$
m_2(0) - m_2(p_C) \ge \tfrac12\lVert g\rVert\min\!\Big(\Delta,\ \frac{\lVert g\rVert}{\lVert B\rVert}\Big). \tag{5.12}
$$

**证明**：令 $\psi(\alpha) = \alpha\lVert g\rVert^2 - \tfrac12\alpha^2 g^\top Bg$，可行域 $\alpha\in[0, \bar\alpha]$，其中 $\bar\alpha = \Delta/\lVert g\rVert$。

- **情形 (a)** $g^\top Bg\le0$：$\psi$ 递增，取 $\alpha=\bar\alpha$，$\psi(\bar\alpha) \ge \bar\alpha\lVert g\rVert^2 = \Delta\lVert g\rVert$，满足 (5.12)。
- **情形 (b)** $g^\top Bg>0$，且无约束最优点 $\alpha^* = \lVert g\rVert^2/g^\top Bg \le \bar\alpha$：$\psi(\alpha^*) = \frac{\lVert g\rVert^4}{2g^\top Bg} \ge \frac{\lVert g\rVert^4}{2\lVert B\rVert\lVert g\rVert^2} = \frac{\lVert g\rVert^2}{2\lVert B\rVert}$。
- **情形 (c)** $g^\top Bg>0$，且 $\alpha^*>\bar\alpha$，即 $g^\top Bg < \lVert g\rVert^3/\Delta$：$\psi(\bar\alpha) = \Delta\lVert g\rVert - \frac{\Delta^2 g^\top Bg}{2\lVert g\rVert^2} > \Delta\lVert g\rVert - \frac{\Delta\lVert g\rVert}{2} = \frac{\Delta\lVert g\rVert}{2}$。

三种情形都满足 (5.12)。 $\blacksquare$

### 推论 7（$\rho \to 1$，收敛速率 $O(\Delta^2)$）

设 $B = \nabla^2 f(x)$，$g\ne0$，步 $p$ 满足 $\lVert p\rVert\le\Delta$，且下降量至少达到 Cauchy 点的水平（精确子问题的解 (1.13) 自然满足，因为 $p_C$ 是可行点）。则当 $\Delta \le \lVert g\rVert/\lVert B\rVert$ 时

$$
|\rho - 1| \le \frac{L\Delta^3/6}{\tfrac12\lVert g\rVert\Delta} = \frac{L}{3\lVert g\rVert}\Delta^2. \tag{5.13}
$$

**证明**：把 (3.19) 的分子用定理 5 放大，分母用定理 6 缩小。 $\blacksquare$

这就是信赖域方法"缩小 $\Delta$ 终能接受步长"的数学依据：只要不在驻点，$\Delta$ 足够小时 $\rho > 3/4$ 必然成立。实验 E3 测得 $|1-\rho|$ 关于 $\Delta$ 的斜率为 **2.005**，与 (5.13) 一致。

---

## 6. Worked Numerical Examples 数值例题

> 全部数值由 `python code/worked_examples.py` 输出。

### 6.1 经典数值计算例题

**例 6.1.1　Taylor 多项式逼近 $e^{0.5}$**（$x=0$，$h=0.5$，$M_{n+1} = e^{0.5}$）

真值 $e^{0.5} = 1.648721270700$。

| $n$ | $T_n(0.5)$ | 实际误差 | Lagrange 界 (1.2) |
|---|---|---|---|
| 0 | 1.000000000000 | $6.487\times10^{-1}$ | $8.244\times10^{-1}$ |
| 1 | 1.500000000000 | $1.487\times10^{-1}$ | $2.061\times10^{-1}$ |
| 2 | 1.625000000000 | $2.372\times10^{-2}$ | $3.435\times10^{-2}$ |
| 3 | 1.645833333333 | $2.888\times10^{-3}$ | $4.294\times10^{-3}$ |

每一阶的实际误差都低于界，比值约为 0.67–0.79。原因是界取的是 $\xi = 0.5$ 时的最大值，而实际的 $\xi$ 更靠近 0。

**例 6.1.2　$e^x$ 在 $x=0$ 处的三种差分**（真值 $f'(0)=f''(0)=1$）

| $h$ | 方法 | 数值 | 误差 | 主项预测 |
|---|---|---|---|---|
| 0.1 | 前向 | 1.051709180756 | $5.170918\times10^{-2}$ | $h/2 = 5.0\times10^{-2}$ |
| 0.1 | 中心 | 1.001667500198 | $1.667500\times10^{-3}$ | $h^2/6 = 1.666667\times10^{-3}$ |
| 0.1 | 二阶 | 1.000833611161 | $8.336112\times10^{-4}$ | $h^2/12 = 8.333333\times10^{-4}$ |
| 0.01 | 前向 | 1.005016708417 | $5.016708\times10^{-3}$ | $5.0\times10^{-3}$ |
| 0.01 | 中心 | 1.000016666750 | $1.666675\times10^{-5}$ | $1.666667\times10^{-5}$ |
| 0.01 | 二阶 | 1.000008333359 | $8.333359\times10^{-6}$ | $8.333333\times10^{-6}$ |

$h$ 缩小 10 倍时，前向差分的误差缩小 10 倍（$O(h)$），中心差分和二阶差分缩小 100 倍（$O(h^2)$）。

**例 6.1.3　最优步长**（$f=e^x$，$x=1$，$F=M_k=e$）

| 精度 | $u$ | 前向 $h^\star$ | 前向 $E^\star$ | 中心 $h^\star$ | 中心 $E^\star$ |
|---|---|---|---|---|---|
| float64 | $1.110\times10^{-16}$ | $2.107\times10^{-8}$ | $5.728\times10^{-8}$ | $6.932\times10^{-6}$ | $6.531\times10^{-11}$ |
| float32 | $5.960\times10^{-8}$ | $4.883\times10^{-4}$ | $1.327\times10^{-3}$ | $5.634\times10^{-3}$ | $4.314\times10^{-5}$ |

### 6.2 Machine Learning 例题：Logistic 回归

**例 6.2.1　单样本梯度检查**：$x=(1,2)$，$y=1$，$\theta=(0.5, 0.25)$。

1. $z = 1\cdot0.5 + 2\cdot0.25 = 1$，$\sigma(1) = 0.731058578630$。
2. $L = \log(1+e) - 1 = 0.313261687518$。
3. 解析梯度 (4.7)：$(\sigma - 1)x = -0.268941421370\times(1,2) = (-0.2689414214,\ -0.5378828427)$。
4. 手算第一个分量（$h = 10^{-4}$）：

$$
\frac{L(\theta+he_1) - L(\theta-he_1)}{2h} = \frac{0.313234794359130 - 0.313288582643435}{2\times10^{-4}} = -0.268941421522.
$$

5. 误差预测 (4.9)：$\ell'''(1) = \sigma(1-\sigma)(1-2\sigma) = -0.090857747673$，于是 $x_1^3\ell'''h^2/6 = -1.514\times10^{-10}$。**实测为 $-1.518\times10^{-10}$**。
6. 不同步长下的相对误差：

| $h$ | $r$ |
|---|---|
| $10^{-2}$ | $1.015\times10^{-5}$ |
| $10^{-4}$ | $1.014\times10^{-9}$ |
| $10^{-6}$ | $2.741\times10^{-11}$ |

$h$ 从 $10^{-2}$ 到 $10^{-4}$ 时，$r$ 缩小 $10^4$ 倍，符合 $O(h^2)$。到 $10^{-6}$ 时，舍入误差开始主导，缩小幅度变小。

7. Hessian (4.8)：$\sigma(1-\sigma) = 0.196611933241$，$H = 0.196612\begin{pmatrix}1&2\\2&4\end{pmatrix}$。这是秩 1 矩阵，因为单样本时 $xx^\top$ 的秩为 1。

**例 6.2.2　局部模型的预测误差**：沿 $p = -0.5g = (0.13447, 0.26894)$，$\lVert p\rVert = 0.3007$。

| 量 | 值 | 与 $f(\theta+p)$ 的差 |
|---|---|---|
| $f(\theta+p)$ | 0.172106676321 | — |
| $m_1(p)$ | 0.132437967197 | $3.967\times10^{-2}$ |
| $m_2(p)$ | 0.176878093732 | $-4.771\times10^{-3}$ |

ared $= 0.14116$，pred $= 0.13638$，$\rho = 1.035$。二次模型的误差比线性模型小一个数量级，$\rho \approx 1$，所以这一步可以接受，并且应当扩大信赖域。

**例 6.2.3　批量版本**（$n=200$，$d=5$，随机种子 0）：梯度检查 $r = 2.224\times10^{-11}$，数值 Hessian (1.9) 与解析 Hessian (4.8) 的相对误差为 $1.138\times10^{-11}$。

### 6.3 Deep Learning 例题

**例 6.3.1　单个 tanh 神经元**：$x=1$，$t=1$，$w=0.5$。

1. $y = \tanh(0.5) = 0.462117157260$
2. $y - t = -0.537882842740$
3. $1 - y^2 = 0.786447732966$
4. $L = \tfrac12(0.537882842740)^2 = 0.144658976257$
5. $dL/dw = (-0.537882842740)(0.786447732966)(1) = -0.423016742274$

| $h$ | $L(w+h)$ | $L(w-h)$ | $D_h^0$ | 绝对误差 |
|---|---|---|---|---|
| $10^{-1}$ | 0.107161551708 | 0.192231644704 | $-0.425350464979$ | $2.334\times10^{-3}$ |
| $10^{-3}$ | 0.144236464013 | 0.145082497968 | $-0.423016977424$ | $2.351\times10^{-7}$ |
| $10^{-5}$ | 0.144654746140 | 0.144663206475 | $-0.423016742299$ | $2.448\times10^{-11}$ |

**例 6.3.2　两层 MLP 的逐层梯度检查**：输入 4 维，隐层 8，3 类，$n=16$，共 $P=67$ 个参数，$h=10^{-5}$。

| 激活 | 损失 | 总 $r$ | $W_1$ | $b_1$ | $W_2$ | $b_2$ |
|---|---|---|---|---|---|---|
| tanh | 1.718404 | $4.05\times10^{-11}$ | $6.89\times10^{-11}$ | $2.48\times10^{-11}$ | $2.97\times10^{-11}$ | $1.77\times10^{-11}$ |
| ReLU | 2.568266 | $3.35\times10^{-11}$ | $4.90\times10^{-11}$ | $2.52\times10^{-11}$ | $2.44\times10^{-11}$ | $3.45\times10^{-11}$ |

这个初始化下，所有预激活与折点的距离 $\min|A_1| = 8.57\times10^{-3}$，远大于 $h=10^{-5}$，所以 ReLU 网络也能通过检查。**把 $h$ 增大到 $10^{-2}$，大于这个距离，ReLU 的 $r$ 立刻跳到 $6.2\times10^{-4}$**（实验 E2）。

---

## 7. NumPy Implementation 公式 ↔ 代码对照

文件：`code/taylor_fd.py`。每个函数的 docstring 都写明了对应的公式编号。

| 公式 | 函数 | 实现要点 |
|---|---|---|
| (1.1) $T_n$ | `taylor_poly(derivs, h)` | `sum(d * h**k / k!)` |
| (1.2) Lagrange 界 | `lagrange_bound(M, h, n)` | |
| (1.4) $D_h^+$ | `forward_diff(f, x, h)` | 1 次额外求值 |
| (1.5) $D_h^0$ | `central_diff(f, x, h)` | 2 次求值，误差 $O(h^2)$ |
| (1.6) $D_h^2$ | `second_diff(f, x, h)` | |
| (1.8) $g_{\text{num}}$ | `numerical_grad(f, x, h)` | 原地扰动 `x[i]`，**每次求值后恢复** |
| (1.9) $H_{\text{num}}$ | `numerical_hessian(grad_fn, x, h)` | 对梯度做中心差分并对称化 |
| (1.10) $r$ | `relative_error(a, b)` | 分母加 $\tau$，防止除以零 |
| (1.11)(1.12) | `linear_model`, `quadratic_model` | |
| (1.13) | `tr_subproblem_exact(g, B, Δ)` | 特征分解，对 $\lambda$ 二分求解 |
| (1.14) $\rho$ | `rho_ratio(f, x, p, f0, g, B)` | 同时返回 ared 和 pred |
| (1.15) $u$ | `U64`, `U32` | `np.finfo(...).eps / 2` |
| (3.9)(3.10) | `total_error_forward`, `optimal_h_forward` | |
| (3.12)(3.13) | `total_error_central`, `optimal_h_central` | |
| (3.20) $p_C$ | `cauchy_point(g, B, Δ)` | |
| (4.6)–(4.8) | `logistic_loss/grad/hess` | `np.logaddexp(0, z)` 保证数值稳定 |
| (4.10)(4.11) | `single_neuron_loss/grad` | |
| (4.12)(4.13) | `MLP.loss`, `MLP.grad` | 手写反向传播，参数展平为一个向量 |
| — | `trust_region(...)` | Nocedal & Wright Alg. 4.1：$\rho<\tfrac14$ 时 $\Delta\gets\Delta/4$；$\rho>\tfrac34$ 且步长贴边时 $\Delta\gets 2\Delta$ |

核心函数 (1.8) 的实现如下：

```python
def numerical_grad(f, x, h=1e-5, method="central"):
    x = np.array(x, dtype=np.float64, copy=True)   # 强制 float64，不改动调用者的数组
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h; fp = f(x)                  # f(x + h e_i)
        x[i] = old - h; fm = f(x)                  # f(x - h e_i)
        g[i] = (fp - fm) / (2 * h)                 # 公式 (1.5)
        x[i] = old                                 # 恢复！否则后续分量全错
    return g
```

MLP 反向传播 (4.13) 与代码逐行对应：

```python
dZ = P.copy(); dZ[np.arange(n), Y] -= 1; dZ /= n   # ∂L/∂Z = (P − Y)/n
dW2 = h1.T @ dZ;  db2 = dZ.sum(0)                  # H1ᵀ ∂L/∂Z,  1ᵀ ∂L/∂Z
dA1 = (dZ @ W2.T) * self._dact(a1, h1)             # (∂L/∂Z W2ᵀ) ⊙ φ'(A1)
dW1 = X.T @ dA1;  db1 = dA1.sum(0)                 # Xᵀ ∂L/∂A1,  1ᵀ ∂L/∂A1
```

---

## 8. PyTorch Verification 自动微分验证

文件：`code/verify_torch.py`。全部使用 `torch.float64`。每项检查都有容差，容差由本讲的误差公式**推出**，而不是随手设定。完整输出见 `verify_torch_output.txt`，结果为 **23/23 PASS**。

| 编号 | 验证内容 | 方法 | 实测误差 | 容差 |
|---|---|---|---|---|
| V1 | $e^x$ 在 0 处 0–4 阶导数均为 1 | 重复 `autograd.grad(create_graph=True)` | $0$ | $10^{-15}$ |
| V1 | $(D_h^+ - f')/h \to f''/2$（$f=\sin x\, e^x$，$x=0.7$，$h=10^{-3}$） | autograd 求 $f''$ | $5.2\times10^{-5}$ | $5\times10^{-4}$ |
| V1 | $(D_h^0 - f')/h^2 \to f'''/6$ | autograd 求 $f'''$ | $9.1\times10^{-7}$ | $1\times10^{-4}$ |
| V1 | $(D_h^2 - f'')/h^2 \to f''''/12$ | autograd 求 $f''''$ | $1.6\times10^{-4}$ | $1\times10^{-2}$ |
| V2 | Logistic 梯度 (4.7) | `torch.autograd.grad` | $1.2\times10^{-16}$ | $10^{-14}$ |
| V2 | Logistic Hessian (4.8) | `torch.autograd.functional.hessian` | $3.6\times10^{-16}$ | $10^{-14}$ |
| V2 | 中心差分梯度与 autograd 对比 | (1.8) | $2.2\times10^{-11}$ | $10^{-8}$ |
| V3 | MLP 手写反向传播 (4.13)，tanh / ReLU | autograd | $9.9\times10^{-17}$ / $2.7\times10^{-17}$ | $10^{-14}$ |
| V3 | `torch.autograd.gradcheck`，tanh / ReLU | `eps=1e-6` | True / True | — |
| V4 | Rosenbrock 梯度与 Hessian | autograd | $\le 6.1\times10^{-17}$ | $10^{-15}$ |
| V4 | **积分余项恒等式 (5.10)**，$\lVert p\rVert = 0.5$ | 20 点 Gauss–Legendre 积分 + autograd Hessian | $2.0\times10^{-15}$ | $5\times10^{-14}$ |
| V5 | 单神经元 (4.11) | autograd | $0$ | $10^{-15}$ |

**容差的来源**：

- V1 中容差取 $10\times$（下一阶截断项 + 舍入项）。例如中心差分取 $10(h^2 + uF/h^3)/|f'''/6|$。
- V4 中当 $\lVert p\rVert = 0.01$ 时，$E_2 \approx 10^{-5}$ 由两个约 24 的数相减得到，存在相消误差 $\sim uF/|E_2|$。所以容差设为 $100\,uF/|E_2| = 6\times10^{-9}$，实测 $1.7\times10^{-10}$。

> 第一版脚本把这个容差写死成 $10^{-10}$，结果 FAIL。这本身就是 §3.4 的一个实例：**减法相消会把舍入误差放大 $F/|E|$ 倍**。

---

## 9. Experimental Analysis 实验与结果分析

> `python code/experiments.py`；随机种子固定；数值见 `results.json`。

### E1　截断误差与舍入误差的 V 形曲线

**设置**：$f(x)=e^x$，$x=1$，$h \in [10^{-16}, 1]$ 上取 321 个对数均匀点，分别在 float64 和 float32 下计算。每个 $h$ 先做 `h = (x+h) - x`，保证 $x\pm h$ 可以精确表示。

![fig1](figures/fig1_error_vs_h.png)

| float64 | 理论 $h^\star$ | 实测 $h^\star$ | 理论 $E^\star$（上界） | 实测 $E^\star$ |
|---|---|---|---|---|
| 前向 | $2.11\times10^{-8}$ | $3.55\times10^{-9}$ | $5.73\times10^{-8}$ | $1.61\times10^{-9}$ |
| 中心 | $6.93\times10^{-6}$ | $2.24\times10^{-6}$ | $6.53\times10^{-11}$ | $5.84\times10^{-12}$ |
| 二阶 | $2.70\times10^{-4}$ | $1.58\times10^{-4}$ | $3.31\times10^{-8}$ | $8.91\times10^{-9}$ |

| float32 | 理论 $h^\star$ | 实测 $h^\star$ | 理论 $E^\star$ | 实测 $E^\star$ |
|---|---|---|---|---|
| 前向 | $4.88\times10^{-4}$ | $1.12\times10^{-4}$ | $1.33\times10^{-3}$ | $1.03\times10^{-4}$ |
| 中心 | $5.63\times10^{-3}$ | $3.55\times10^{-3}$ | $4.31\times10^{-5}$ | $2.06\times10^{-6}$ |

**拟合斜率**（float64，对 $\log_{10}$ 误差关于 $\log_{10} h$ 做线性回归）：

| 区间 | 前向 | 中心 | 二阶 | 理论值 |
|---|---|---|---|---|
| 截断区 $h\in[10^{-3}, 10^{-1}]$ | 1.006 | 2.000 | 2.000 | 1, 2, 2 |
| 舍入区 $h\in[10^{-14}, 10^{-11}]$ | −0.947 | −0.880 | — | −1 |

**分析**：

1. 截断区的斜率与定理 2 吻合到小数点后两位。
2. 舍入区斜率接近 −1。实际误差在虚线上界下方随机散布，因为各个 $\delta$ 的符号随机，经常部分抵消。
3. 实测最优误差比理论上界小 4–35 倍，实测 $h^\star$ 约为理论值的 0.17–0.63 倍。量级一致，说明误差模型抓住了主要机制，但界本身偏保守，因为它按最坏情况把所有舍入误差同号相加。
4. 在 float32 下，中心差分的最好结果也只有约 $2\times10^{-6}$，比 float64 差 5 个数量级。图中 $h<10^{-7}$ 的空白段对应 $x+h = x$（$h$ 被舍入成 0）。**梯度检查必须用 float64。**

### E2　MLP 梯度检查：tanh 与 ReLU

**设置**：与例 6.3.2 相同的网络和数据。先固定一个初始化扫描 $h \in [10^{-10}, 10^{-1}]$，再取 300 个随机初始化，分别在 $h=10^{-3}$ 和 $h=10^{-5}$ 下做检查。

![fig2](figures/fig2_gradcheck_mlp.png)

**固定初始化**（左图）：

- tanh 的最优 $h = 10^{-5}$，$r = 4.0\times10^{-11}$。
- ReLU 在 $h \le 10^{-3}$ 时与 tanh 一样呈 V 形。但当 $h$ 超过折点距离 $8.57\times10^{-3}$ 后，$r$ 从约 $10^{-7}$ **跳变**到 $6.2\times10^{-4}$。
- $h=10^{-10}$ 时两者都退化到 $r\approx3\times10^{-6}$（舍入主导），所以 $h$ 太小同样会导致"假失败"。

**300 个随机初始化**（右图，横轴是 $\min|A_1|/h$）：

| | $h$ | 中位数 $r$ | 最大 $r$ | $r>10^{-6}$ 的比例 |
|---|---|---|---|---|
| tanh | $10^{-3}$ | $1.98\times10^{-7}$ | $4.98\times10^{-7}$ | 0% |
| tanh | $10^{-5}$ | $4.63\times10^{-11}$ | $9.92\times10^{-11}$ | 0% |
| ReLU | $10^{-3}$ | $4.70\times10^{-8}$ | $4.03\times10^{-2}$ | **13.0%** |
| ReLU | $10^{-5}$ | $3.41\times10^{-11}$ | $8.71\times10^{-11}$ | 0% |

在 ReLU、$h=10^{-3}$ 的情形中：有 11.7% 的初始化存在 $\min|A_1|<h$，这些初始化**全部**检查失败（100%）。其余初始化中仍有 1.5% 失败。

**分析**：

1. 失败与"折点是否落在扰动范围内"几乎一一对应，这正是定理 4 推论描述的情况：$f$ 在 $[x-h,x+h]$ 上不光滑，Taylor 展开失效。手写梯度本身是对的，V3 已用 autograd 确认误差为 $10^{-17}$ 量级。
2. 那 1.5% 的"无折点失败"说明 $\min|A_1|<h$ 只是近似判据。扰动 $W_1$ 的一个元素时，$A_1$ 的变化量是 $h\,|x_{ij}|$，输入 $|x_{ij}|$ 可以达到 2–3。更准确的判据应为 $|A_{1}| < h\,|x_{ij}|$。
3. tanh 在 $h=10^{-3}$ 时的中位数 $r\approx2\times10^{-7}$，与 (5.3) 的 $h^2$ 截断项量级一致。

### E3　局部模型的预测误差，以及 $\rho\to1$

**设置**：Rosenbrock 函数 $f=(1-x_1)^2+100(x_2-x_1^2)^2$，取点 $x=(-1.2, 1)$。

- 左图：沿随机单位方向 $d$ 取 $p=td$，$t\in[10^{-4},1]$，测 $|E_1|$ 和 $|E_2|$。
- 右图：对每个 $\Delta$ 精确求解子问题 (1.13)，测 $|1-\rho|$。

![fig3](figures/fig3_model_error_rho.png)

| 量 | 拟合斜率 | 理论（定理 5、推论 7） |
|---|---|---|
| $\lvert E_1(p)\rvert$ 关于 $\lVert p\rVert$ | 1.999 | 2 |
| $\lvert E_2(p)\rvert$ 关于 $\lVert p\rVert$ | 3.000 | 3 |
| $\lvert 1-\rho\rvert$ 关于 $\Delta$ | 2.005 | 2 |

| $\Delta$ | $10^{-4}$ | $10^{-3}$ | $10^{-2}$ | $10^{-1}$ | $0.3$ | $1$ |
|---|---|---|---|---|---|---|
| $\rho$ | 1.0000000 | 1.0000019 | 1.0002 | 1.0263 | 1.0135 | 1.0028 |

**分析**：

1. 三个斜率与理论值吻合到千分位。
2. $\Delta>0.15$ 后 $|1-\rho|$ **反而下降**。原因是 $\Delta$ 足够大时，精确子问题的解变成球内部的 Newton 步，$\lVert p\rVert$ 不再随 $\Delta$ 增大，推论 7 中 $\lVert p\rVert=\Delta$ 的前提不再成立。这说明 (5.13) 只是局部结论。
3. 在 $\Delta = 0.1$ 附近 $\rho = 1.026 > 1$：实际下降比预测的还多，模型在这里**低估**了下降。

### E4　信赖域优化：精确子问题与 Cauchy 点

**设置**：在 Rosenbrock 上从 $(-1.2,1)$ 出发，$\Delta_0=1$，$\Delta_{\max}=10$，$\eta=0.1$，停止条件 $\lVert g\rVert<10^{-8}$。

![fig4](figures/fig4_trust_region.png)

| 子问题求解器 | 迭代次数 | 被拒绝的步 | $f$ 终值 | $\lVert g\rVert$ 终值 | $\rho$ 中位数 | $\rho>0.75$ 的比例 |
|---|---|---|---|---|---|---|
| 精确 (1.13) | **25** | 3 | $3.4\times10^{-19}$ | $6.4\times10^{-9}$ | 1.006 | 76% |
| Cauchy 点 (3.20) | **19 490** | 2 | $7.9\times10^{-17}$ | $1.0\times10^{-8}$ | 1.000 | 99.98% |

**分析**：

1. 两者都收敛到 $(1,1)$，与定理 6 保证的全局收敛性一致。但 Cauchy 点版本慢了约 **780 倍**。
2. 一个反直觉的现象：Cauchy 点版本几乎每步 $\rho\approx1$，模型预测非常准，但每一步都很短。它只沿最速下降方向前进，在狭长的香蕉形谷底来回锯齿（左图蓝线）。**$\rho\approx1$ 只说明模型可信，不说明步长好。**
3. 精确版本有三步被拒绝（第 1、8、11 步，$\rho = -0.43, -0.71, 0.06$），这三步和第 18 步（$\rho=0.22$）之后 $\Delta$ 都缩小为原来的 1/4（右图）。最后 6 步 $\rho\in[0.98, 1.09]$，步长落在信赖域内部，即纯 Newton 步。此时 $f$ 依次为 $4.1\times10^{-3}\to1.3\times10^{-3}\to1.0\times10^{-4}\to7.5\times10^{-7}\to6.4\times10^{-11}\to3.4\times10^{-19}$，有效数字每步大约翻倍，这是二次收敛的特征（中图红线末端的陡降）。

### 实验总结

| 理论预测 | 实验验证 |
|---|---|
| 前向 $O(h)$、中心 $O(h^2)$ | 斜率 1.006 / 2.000 |
| 舍入误差 $\propto 1/h$ | 斜率 −0.95 / −0.88 |
| float64 中心差分最优 $h\sim10^{-5}$–$10^{-6}$ | 实测 $2.2\times10^{-6}$，梯度检查 $h=10^{-5}$ 时 $r\sim10^{-11}$ |
| 非光滑点会让梯度检查失效 | ReLU：折点落在 $h$ 内时 100% 失败 |
| $E_1 = O(\lVert p\rVert^2)$，$E_2 = O(\lVert p\rVert^3)$ | 斜率 1.999 / 3.000 |
| $\lvert1-\rho\rvert = O(\Delta^2)$ | 斜率 2.005 |
| 积分余项恒等式 (5.10) | autograd + 数值积分，相对误差 $2\times10^{-15}$ |

---

## 10. Research Limitations 研究局限性

1. **舍入模型是理想化的。** 定理 3 假设 $\hat f$ 的相对误差只有 $u$。真实的损失函数要对 $n$ 个样本求和，经过 exp、log 等运算，误差更接近 $c\cdot u$，其中 $c$ 可能是 $O(n)$ 或条件数量级。这会让真实的最优 $h$ 偏大。另一方面，E1 显示误差界本身偏保守 4–35 倍。所以 $h^\star$ 公式只能确定数量级，不能当作精确值。

2. **不可导点。** ReLU、max-pooling、$|x|$、L1 正则、hinge loss 都会让 Taylor 展开的前提失效。E2 中只要折点落在扰动范围内，检查 100% 失败；即使 $\min|A_1|>h$ 也有 1.5% 失败。本讲给出的判据 $|A|<h|x_{ij}|$ 只覆盖第一层。更深的网络中，折点之间的相互作用没有分析。

3. **随机性。** Dropout、训练模式下的 BatchNorm、数据增强会让 $f$ 本身变得随机，这时 $f(x+h)-f(x-h)$ 中包含 $O(1)$ 的噪声，除以 $h$ 后完全不可用。本讲的实验都是确定性的，没有涉及这种情况。实践中需要固定随机种子或切换到 eval 模式。

4. **计算代价。** 完整梯度检查需要 $2P$ 次前向计算。$P=67$ 时可以忽略，但 $P\sim10^6$ 以上时不可行。可以只检查随机抽取的部分坐标，或做方向检查：用 $(f(x+hv)-f(x-hv))/2h$ 与 $\nabla f^\top v$ 比较，只需两次前向计算。本讲没有对这些变体做误差分析。

5. **低精度。** E1 显示 float32 下有限差分的最佳精度只有 $10^{-6}$ 量级。bf16、fp16 更差，$u\approx 4\times10^{-3}$ 或 $5\times10^{-4}$。混合精度训练中的梯度错误，无法用有限差分在原精度下检测。

6. **二次模型是局部的。** 定理 5 需要 Hessian Lipschitz 连续，且只在小步长时有意义。E3 中 $\Delta>0.15$ 后 $|1-\rho|$ 不再遵循 $O(\Delta^2)$。深度网络的 Hessian 通常不定、病态，Lipschitz 常数 $L$ 未知，所以 (5.13) 无法直接用来设定 $\Delta$。

7. **子问题求解器无法扩展到大规模。** `tr_subproblem_exact` 需要特征分解，存储 $O(d^2)$、计算 $O(d^3)$，只适用于本讲的二维问题；而且只近似处理了 hard case（$g$ 与最小特征向量正交）。大规模问题应使用 Steihaug-CG 或 Lanczos 方法，本讲没有实现。

8. **实验规模小。** 实验只用了二维 Rosenbrock 和 67 个参数的 MLP。随着网络宽度和 batch 增大，"至少一个预激活落在 $h$ 内"的概率会趋近 1。E2 中 11.7% 这个数字不能外推到大网络。

9. **未覆盖的方法。** 复步长微分 $\operatorname{Im} f(x+ih)/h$ 没有减法相消，$h$ 可以取 $10^{-20}$，精度达到机器精度，但要求 $f$ 可以解析延拓。Richardson 外推可以把中心差分提升到 $O(h^4)$。这两种方法留作后续研究。

---

### 参考文献

- J. Nocedal, S. J. Wright. *Numerical Optimization*, 2nd ed., Springer, 2006. 第 4 章（信赖域）、第 8 章（有限差分导数）。
- N. J. Higham. *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002. 第 1–2 章（浮点误差模型）。
- A. R. Conn, N. I. M. Gould, Ph. L. Toint. *Trust-Region Methods*, SIAM, 2000.
