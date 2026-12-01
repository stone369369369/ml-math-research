# 逐行阅读：Python ↔ 数学公式

以下行号对应原始 `projects/` 中五个模块（不含空行）。一行中用分号连接的语句分别解释。建议先遮住答案手算，再运行代码。

## 1. [regression.py](../projects/regression.py)

数学模型：预测 ŷ = Xθ，残差 e = ŷ − y，损失 L = eᵀe/(2n)，梯度 ∇L = Xᵀe/n。

| 行 | 代码或操作 | 数学意义 |
|---|---|---|
| 1 | import numpy | 向量矩阵运算 |
| 4 | loss_grad | 定义从参数到损失及梯度的函数 |
| 5 | X @ theta - y | 每个预测减真实值，e = Xθ − y |
| 6 | mean(e²)/2; X.T@e/n | L = Σeᵢ²/(2n)；对 θⱼ 求偏导得到 ΣXᵢⱼeᵢ/n |
| 9 | run | 实验入口 |
| 10 | default_rng(42) | 固定随机种子 |
| 11 | uniform | xᵢ ∼ U(−2,2) |
| 12 | 2*x+1+noise | yᵢ = 2xᵢ+1+εᵢ，ε ∼ N(0,0.15²) |
| 13 | column_stack | X 每一行为 [xᵢ,1]，偏置纳入矩阵 |
| 14 | arange | 训练 180，测试 60，避免测试泄漏 |
| 15 | zeros | θ₀ = (0,0) |
| 16 | history | 保存迭代损失 |
| 17 | eps | 数值微分步长 |
| 18 | loss_grad | 解析梯度 |
| 19 | eye; central difference | eⱼ 为单位向量，gⱼ ≈ [L(θ+εeⱼ)−L(θ−εeⱼ)]/(2ε) |
| 20 | range(200) | 200 次参数更新 |
| 21 | loss_grad | 当前 L 与 ∇L |
| 22 | append | 记录当前 L |
| 23 | theta -= .08*g | θₜ₊₁ = θₜ − 0.08∇L |
| 24 | lstsq | 求解最小二乘，满足 XᵀXθ = Xᵀy |
| 25 | subplots | 创建双图 |
| 26 | scatter train | 绘制训练样本 |
| 27 | scatter test | 绘制留出样本 |
| 28 | linspace | 100 个均匀绘图点 |
| 29 | theta[0]*grid+theta[1] | 绘制 ŷ = wx+b |
| 30 | legend; set | 标签和坐标轴 |
| 31 | semilogy; set | 对数纵轴，观察收敛速度 |
| 32 | layout; save; close | 排版、保存和释放图形 |
| 33 | return | 记录权重、基准解、最大梯度误差、测试 MSE、起末损失 |

手算例题：X 的一行为 [2,1]，θ=(1,1)，y=5。e=−2，L=2，∂L/∂w=−4，∂L/∂b=−2，更新 θ=(1.32,1.16)。

## 2. [optimizers.py](../projects/optimizers.py)

随机梯度 g = X_Bᵀ(X_Bw−y_B)/|B|。动量 mₜ=βmₜ₋₁+(1−β)gₜ；Adam vₜ=β₂vₜ₋₁+(1−β₂)gₜ²，每个分量独立计算。

| 行 | 代码或操作 | 数学意义 |
|---|---|---|
| 1 | import numpy | 数组运算 |
| 4 | optimize | 输入优化器、种子、迭代数和学习率 |
| 5 | rng | 重现同一随机序列 |
| 6 | comment | 二次目标的近似条件数 |
| 7 | normal * [1,sqrt(30)] | 两维特征方差比约 30 |
| 8 | X @ [2,-1]+noise | 生成线性标签 |
| 9 | lstsq | 精确最小二乘参数 w* |
| 10 | zeros | w₀=m₀=v₀=0 |
| 11 | optimal | 最优目标 L(w*) |
| 12 | history | 保存目标差 |
| 13 | range(1,steps+1) | t 从 1 起便于偏差修正 |
| 14 | integers | 有放回抽取 32 个样本 |
| 15 | X[idx].T @ residual / n | 小批量无偏梯度估计 |
| 16 | SGD | 更新方向 gₜ |
| 17 | Momentum | 选择 EMA 动量 |
| 18 | .9*m+.1*g | 指数移动平均，方向 mₜ |
| 19 | Adam | 选择自适应优化器 |
| 20 | m; v | 一阶矩 mₜ、未中心化二阶矩 vₜ |
| 21 | bias correction | m̂=m/(1−0.9ᵗ)，v̂=v/(1−0.999ᵗ)，方向 m̂/(√v̂+ε) |
| 22 | raise | 未知方法报错 |
| 23 | w -= lr*update | 参数更新 |
| 24 | max(...,1e-16) | L(w)−L(w*)，设置图形数值下界 |
| 25 | asarray | 返回收敛曲线 |
| 28–29 | run; subplots | 实验入口、画布、指标字典 |
| 30–31 | method, lr loops | 三种算法 × 三种学习率 |
| 32 | array | 每种组合运行五个相同种子 |
| 33 | median | 每次迭代的中位数 |
| 34 | key | 标识实验条件 |
| 35 | quantile | 最终中位数及四分位区间 |
| 36–38 | if; semilogy; fill_between | 固定学习率绘制曲线及种子波动 |
| 39–40 | set; save; return | 保存图与指标 |

手算例题：g=2、m₀=v₀=0，Adam 第一步 m=0.2、v=0.004，修正后 m̂=2、v̂=4，因此更新约为 −η。对确定性二次目标，GD 误差满足 eₜ₊₁=(I−ηH)eₜ，要求 0<η<2/λmax；不能直接把这一结论套用 Adam。

## 3. [autodiff.py](../projects/autodiff.py)

反向模式：若 z=f(u,v)，上游梯度为 ∂L/∂z，则 u 的梯度累加 (∂L/∂z)(∂z/∂u)。共享节点必须累加，不能覆盖。

| 行 | 代码或操作 | 数学意义 |
|---|---|---|
| 1–2 | math; numpy | 标量函数及实验运算 |
| 5–6 | Value; init | 计算图的标量节点 |
| 7 | data; grad; parents | 数值、伴随梯度、父节点及局部导数 |
| 8–9 | staticmethod; coerce | 把常数包装成节点 |
| 10–12 | add; radd | z=u+v，局部导数均为1；支持反向加法 |
| 13–15 | mul; rmul | z=uv，局部导数分别 v、u |
| 16 | neg | −u=(-1)u |
| 17–18 | sub; rsub | u−v=u+(−v)，支持反向减法 |
| 19 | pow | d(uᵖ)/du=puᵖ⁻¹ |
| 20–21 | tanh | z=tanh(u)，局部导数1−z² |
| 22–23 | backward; topo,seen | 反向累积；初始化排序及访问集合 |
| 24–25 | visit; seen | 深度优先遍历，避免重复访问 |
| 26 | seen.add | 标记已访问 |
| 27 | visit parents | 先排序依赖节点 |
| 28–29 | append; visit self | 后序拓扑排序，从输出触发遍历 |
| 30 | grad=0 | 清除历史梯度 |
| 31 | self.grad=1 | ∂L/∂L=1 |
| 32 | reversed | 从输出反向遍历 |
| 33 | parent.grad += ... | 链式法则＋多条路径求和 |
| 36 | fn | L=tanh(xy+x)+(x−y)² |
| 39–41 | run; rng; points | 100 组高斯输入及误差容器 |
| 42 | scalar | 同一个普通数值函数 |
| 43–44 | loop; Value; backward | 每个输入构建图并自动求导 |
| 45–46 | eps; numerical g | 分别对 x、y 作中心差分 |
| 47 | error; extend | 保存自动梯度、数值梯度及最大差值 |
| 48 | scatter; hist; save | 对照散点图及误差分布 |
| 49 | return | 样本数、最大误差、中位数误差 |

手算例题：L=x²+x，x=3。乘法节点两条边各贡献 3，加法中的直接路径贡献 1，最终 3+3+1=7。

## 4. [jacobian.py](../projects/jacobian.py)

矩阵元素 Jᵢⱼ=∂yᵢ/∂xⱼ。Softmax Jacobian = diag(s)−ssᵀ。全网络 J=J_d⋯J₁。

| 行 | 代码或操作 | 数学意义 |
|---|---|---|
| 1 | numpy | 矩阵运算 |
| 4–5 | softmax_jacobian | 减最大值避免 exp 溢出；归一化；diag(s)−ssᵀ |
| 8–9 | gradients; rng | 指定深度、随机种子、残差与宽度 |
| 10 | h; eye | 初始输入；∂h₀/∂h₀=I |
| 11 | layer loop | 逐层复合 |
| 12 | W | 随机矩阵，标准差0.7/√width |
| 13 | tanh; D | a=tanh(Wh)，D=diag(1−a²)W；广播将每行乘对应导数 |
| 14–15 | residual | h'=h+a/√d，J'=(I+D/√d)J |
| 16–17 | plain | h'=a，J'=DJ |
| 18 | norm(J,2) | 最大奇异值，即最大方向放大倍率 |
| 21–22 | run; depths; fig | 六个深度和实验容器 |
| 23–24 | flag; label | 有无残差两个条件 |
| 25 | vals; median; quantile | 十种子谱范数、中位数与 IQR |
| 26 | semilogy; fill; results | 对数曲线、区间、保存结果 |
| 27 | legend; set; save | 保存比较图 |
| 28 | softmax row sum | ΣⱼJᵢⱼ=0，验证 softmax 平移不变 |
| 29 | return | 返回所有指标 |

例题：s=(0.7,0.3)，对角 0.21，非对角 −0.21。若所有层的谱范数 ≤ c<1，则整体谱范数 ≤ cᵈ。反之，仅有单层范数较大不能保证整体爆炸。

## 5. [hessian.py](../projects/hessian.py)

令 aᵢ=tanh(wxᵢ)，rᵢ=vaᵢ−yᵢ，dᵢ=xᵢ(1−aᵢ²)，qᵢ=−2xᵢ²aᵢ(1−aᵢ²)。L=Σrᵢ²/(2n)。

| 行 | 代码或操作 | 数学意义 |
|---|---|---|
| 1 | numpy | 向量与矩阵运算 |
| 4–5 | loss_grad_hessian | 对两参数非线性网络求损失与一二阶导 |
| 6 | w,v; a; d; dd | 拆分参数，计算激活与对 w 的一阶、二阶导 |
| 7 | r; J; g | 残差；每行 [vdᵢ,aᵢ]；g=Jᵀr/n |
| 8 | J.T@J/n + ... | H=Σ(jᵢjᵢᵀ+rᵢ∇²rᵢ)/n，第二项保留非线性残差曲率 |
| 9 | return | 损失、梯度、Hessian |
| 12–13 | run; x; y | 81 个输入，目标1.5tanh(1.2x) |
| 14 | grid; Z; theta; trace; eigs | 101×101 参数网格、初值和轨迹容器 |
| 15–16 | loop; eigvalsh; update | 150 次 GD；记录对称 Hessian 的两个特征值与参数 |
| 17 | arrays; contour; plot; save | 损失曲面等高线、优化轨迹及特征值曲线 |
| 18 | Hnum | 对梯度作中心差分，逐列验证 Hessian |
| 19 | return | 初末损失、参数、原点与终点谱、Hessian 数值误差 |

手算例题：f=x²−y²，H=diag(2,−2)，原点为梯度为零的鞍点。非凸目标直接使用 Newton 可能不是下降方向；研究扩展通过 H+λI 的特征值平移和 Armijo 回溯确保下降方向及步长。

## 6. PyTorch 对照与实验代码

`torch_checks.py` 的 `requires_grad=True` 追踪参数，`loss.backward()` 计算反向梯度，`optimizer.zero_grad()` 清除累积梯度，`step()` 执行更新。`torch.func.jacrev(f)` 计算向量输出对输入的 Jacobian；`torch.func.hessian(loss)` 计算梯度的导数；`torch.func.jvp(torch.func.grad(loss), (t,), (v,))` 计算 Hv，而非显式存储完整矩阵。`assert_allclose` / `assert_close` 比较两个独立实现的数值误差。`run_all.py` 组织实验、图表与报告，`make_reports.py` 不参与求导，只将真实指标插入英文报告，`tests/test_math.py` 负责回归与数学不变量检查。
