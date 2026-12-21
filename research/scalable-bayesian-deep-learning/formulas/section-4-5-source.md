# Section 4.5 — Editable mathematical source

This short companion retains standard LaTeX notation for the eight typeset equations in [the main mathematical report](../MATHEMATICS.md#45-gaussian-moments-and-gradient-covariance-every-intermediate-step). The main report uses pre-rendered SVG versions to avoid long-page math-rendering failures.

### 4.5 Gaussian moments and gradient covariance: every intermediate step

Let $U,V$ be independent standard normal random variables and $h=U^2-1$. From the standard normal density $\varphi(u)=(2\pi)^{-1/2}e^{-u^2/2}$, its derivative satisfies $\varphi'(u)=-u\varphi(u)$. Integrate by parts for positive integer $r$:

```math
\begin{aligned}
\mathbb{E}[U^{2r}]
&=\int_{-\infty}^{\infty}u^{2r}\varphi(u)\,du\\
&=-\int_{-\infty}^{\infty}u^{2r-1}\varphi'(u)\,du\\
&=\left[-u^{2r-1}\varphi(u)\right]_{-\infty}^{\infty}
+(2r-1)\int_{-\infty}^{\infty}u^{2r-2}\varphi(u)\,du\\
&=(2r-1)\mathbb{E}[U^{2r-2}].
\end{aligned}
```

The boundary term vanishes because Gaussian decay dominates any polynomial. Starting from $\mathbb{E}[U^0]=1$,

```math
\begin{aligned}
\mathbb{E}[U^2]&=1(1)=1,\\
\mathbb{E}[U^4]&=3(1)=3,\\
\mathbb{E}[U^6]&=5(3)=15,\\
\mathbb{E}[U^8]&=7(15)=105.
\end{aligned}
```

Expand the centered quadratic and its fourth power. Throughout this section, $\mathrm{Var}$ denotes variance and $\mathrm{Cov}$ denotes covariance:

```math
\begin{aligned}
\mathbb{E}[h]&=\mathbb{E}[U^2]-1=0,\\
\mathbb{E}[h^2]&=\mathbb{E}[U^4-2U^2+1]\\
&=3-2+1=2,\\
\mathbb{E}[h^4]&=\mathbb{E}[U^8-4U^6+6U^4-4U^2+1]\\
&=105-60+18-4+1=60,\\
\mathrm{Var}(h^2)&=\mathbb{E}[h^4]-(\mathbb{E}[h^2])^2\\
&=60-2^2=56.
\end{aligned}
```

Let $c=Vh$, so independence and $\mathbb{E}[V]=0$ give

```math
\begin{aligned}
\mathbb{E}[c]&=\mathbb{E}[V]\mathbb{E}[h]=0,\\
\mathrm{Var}(c)&=\mathbb{E}[V^2]\mathbb{E}[h^2]-0^2=1(2)=2,\\
\mathrm{Cov}(h^2,c)
&=\mathbb{E}[Vh^3]-\mathbb{E}[h^2]\mathbb{E}[c]\\
&=\mathbb{E}[V]\mathbb{E}[h^3]-2(0)=0.
\end{aligned}
```

Set $\delta=a-b$. The one-sample pathwise gradient in Section 4.2 is $g=\delta h^2+c$. Then

```math
\begin{aligned}
\mathbb{E}[g]&=\delta\mathbb{E}[h^2]+\mathbb{E}[c]=2\delta,\\
\mathrm{Var}(g)&=\delta^2\mathrm{Var}(h^2)
+2\delta\mathrm{Cov}(h^2,c)+\mathrm{Var}(c)\\
&=56\delta^2+0+2,\\
\mathrm{Cov}(g,c)&=\delta\mathrm{Cov}(h^2,c)+\mathrm{Var}(c)=2,\\
\lambda^*&=\frac{2}{2}=1.
\end{aligned}
```

For one illustrative draw, $U=2$, $V=0.5$, $a=0.7$, $b=1.2$:

```math
\begin{aligned}
h&=2^2-1=4-1=3,\\
c&=0.5\times3=1.5,\\
g&=(0.7-1.2)\times3^2+1.5\\
&=(-0.5)\times9+1.5\\
&=-4.5+1.5=-3,\\
\widetilde g&=g-\lambda^*c\\
&=-3-1\times1.5=-4.5.
\end{aligned}
```

Neither individual draw must equal the exact mean gradient, which is $2(0.7-1.2)=-1$; unbiasedness concerns the expectation.

**Equal-budget gradient-variance comparison.** With 64 total draws, compare standard Monte Carlo (64 main samples) to a hypothetical oracle control with 16 pilot-budget draws and 48 main samples. First take $a=0.7$ and $b=1.2$:

```math
\begin{aligned}
\mathrm{Var}(\widehat g_{\mathrm{MC}})
&=\frac{56(0.7-1.2)^2+2}{64}\\
&=\frac{56\times0.25+2}{64}\\
&=\frac{16}{64}=0.25,\\
\mathrm{Var}(\widehat g_{\mathrm{CV,oracle}})
&=\frac{56(0.7-1.2)^2}{48}\\
&=\frac{56\times0.25}{48}\\
&=\frac{14}{48}\approx0.291667.
\end{aligned}
```

Closer to the optimum at $a=1.15$,

```math
\begin{aligned}
\mathrm{Var}(\widehat g_{\mathrm{MC}})
&=\frac{56(-0.05)^2+2}{64}\\
&=\frac{56\times0.0025+2}{64}\\
&=\frac{2.14}{64}=0.0334375,\\
\mathrm{Var}(\widehat g_{\mathrm{CV,oracle}})
&=\frac{56(-0.05)^2}{48}\\
&=\frac{56\times0.0025}{48}\\
&=\frac{0.14}{48}\approx0.0029167.
\end{aligned}
```

These are illustrative analytic oracle calculations, not the empirical estimates produced by the fitted control. They demonstrate why pilot cost can dominate away from the optimum while variance reduction may dominate nearby.

