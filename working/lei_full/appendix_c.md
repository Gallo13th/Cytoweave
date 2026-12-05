以下为按扫描页整理的完整提取稿。所有软件环境、安装方式、界面和操作命令均作为原书的历史说明保留，不表示其在当前系统或当前版本中仍然可用。

<!-- printed_page: 177; scan_page: 185; pdf_index_0: 184; image: page-185.jpg -->

# 附录 C　XPPAUT 软件使用介绍

本讲义的部分数值模拟结果通过 XPPAUT 软件完成。原书将 XPPAUT 介绍为免费的跨平台（Windows、Linux、Mac OS X）动力系统数值模拟和分岔分析软件，实际上包括两部分：微分方程的数值求解部分（XPP）和分岔分析部分（AUTO）。

原书列出的软件与文档获取方式如下：

- XPPAUT 官方网站：`http://www.math.pitt.edu/~bard/xpp/xpp.html`，用于获得源代码和相关文档。
- 各发行版本的安装包：`http://www.math.pitt.edu/~bard/bardware/binary/`。
- 原书称，OS X 或 Windows 用户需要另外安装 X-Server 或 X11 Server。
- 对 Debian Linux 或 Ubuntu Linux，原书给出的安装命令为：

  ```bash
  sudo apt-get install xppaut
  ```

- 原书以 Linux（或 OS X）版本为主，并建议使用 Linux（或 OS X）版本。对 Windows 系列操作系统，原书建议安装 Cygwin，参考 `http://www.cygwin.com/`。安装后点击 `cygwin` 图标运行 Cygwin，出现终端窗口；再在终端中运行命令 `xterm`，进入 X-Server 的终端。原书称，后续操作与 Linux 系统下类似。

原书强调 XPPAUT 功能强大、免费，并将其称为系统生物学研究中不可缺少的软件之一；本附录只介绍最基本的用法，更多内容需参考相关文档。原书还推荐麦吉尔大学非线性动力学研究中心的 XPPAUT 在线教程，称其适合入门并配有大量练习。教程主页及文档下载入口为：

`http://www.cnd.mcgill.ca/computing/doc/xppdoc.html`

## §3.1　建立 ODE 文件

ODE 文件是 XPPAUT 的主要输入文件，用于定义要求解的方程和参数，以及一些控制变量。例如，求解下面的微分方程：

\[
\begin{cases}
\dfrac{\mathrm{d}x}{\mathrm{d}t}=x(\mu-y),\\[6pt]
\dfrac{\mathrm{d}y}{\mathrm{d}t}=-y+\gamma x^{2},
\end{cases}
\tag{3.1}
\]

对应的 ODE 文件开头为：

```text
# eq1.ode
#
# equation
dx/dt=x * (mu-y)
```

<!-- printed_page: 178; scan_page: 186; pdf_index_0: 185; image: page-186.jpg -->

接上页 `eq1.ode`：

```text
dy/dt=-y+gamma*x^2
#
# parameters
par mu=-1, gamma=3
#
# initial conditions
init x=1,y=0
#
# control
@ total=100,bound=100,dt=0.001,noutput=100
#we are done
done
```

这里的 ODE 输入文件包括四部分：方程的定义、参数定义、初始值和控制部分。

- 以 `#` 开头的内容为注释，用于方便阅读。
- 方程采用标准 C 语言的表达格式，输入格式较易阅读；原书未进一步展开，详细解释需参见使用手册。
- 参数定义的每一行以 `par` 开头，每个参数按“参数名=数值”的格式定义。也可以不给出数值，直接写“参数名”，再在主程序窗口中通过 `Param` 定义参数值。
- 不同参数的定义之间以空格或逗号分开。参数名和数值之间、参数名与等号之间不能有空格。例如，`a=1` 正确，而 `a = 1` 不正确。
- 以 `init` 开头的一行定义初值条件，也可以简单地写为 `x(0)=1, y(0)=0`。
- 控制部分以 `@` 表示，用于给出数值模拟的步长、显示和输入等控制参数。本例中求解式（3.1）至 `total=100`，步长为 `dt=0.001`，每 `noutput=100` 步输出一次结果。
- 本例还设置溢出控制 `bound=100`：如果计算过程中遇到大于 100 的输出，则自动终止。
- 控制项还有许多其他参量，程序本身为它们设置了缺省值；如果计算过程中发现问题，需要修改这些缺省值。
- 最后一句 `done` 是文件结束语句，一般情况下并不是必需的。

ODE 文件中还可以定义函数、时滞微分方程和随机微分方程。例如，为求解时滞微分方程

\[
\frac{\mathrm{d}x}{\mathrm{d}t}
=\frac{1}{1+a x(t-\tau)^2}-bx,
\qquad x(s)=0\quad(\tau<s<0),
\tag{3.2}
\]

原书建立如下 ODE 文件：

```text
# eq2.ode
dx/dt=f(delay(x,tau)) - b * x
f(x)=1/(1 + a * x)
par a=1, b=2, tau=2
x(0)=0
@ total=100,bound=100,delay=100,maxstor=50000,dt=0.001,noutput=100
done
```

<a id="tr-081"></a>

【待核：TR-081；printed_page=178；scan_page=186；pdf_index_0=185；image=page-186.jpg；location=式（3.2）与 eq2.ode；reason=式（3.2）与 eq2.ode；status=PARTIAL】

**精修注记：**式（3.2）及上述代码均按扫描件转录。式（3.2）的历史条件印为 \(\tau<s<0\)，未擅加负号；式中分母含 \(a x(t-\tau)^2\)，而 `eq2.ode` 的函数定义为 `f(x)=1/(1 + a * x)`，两者在平方项上不一致，属于原书疑点，本稿不直接改式或改码。

<!-- printed_page: 179; scan_page: 187; pdf_index_0: 186; image: page-187.jpg -->

这里用函数定义的语法定义函数 \(f(x)\)。事实上，`delay(x,tau)` 也是函数。在控制部分，还需要指定最大时滞 `delay=100`，以及需要保存在中间结果的最大容量 `maxstor=50000`。

下面考虑随机微分方程

\[
\mathrm{d}x=x(1-x)\,\mathrm{d}t+\sigma\,\mathrm{d}W_t,
\qquad x(0)=1.
\tag{3.3}
\]

可建立如下 ODE 文件：

```text
dx/dt=x * (1-x) + sigma * w
wiener w
par sigma=0.1
x(0)=1.0
@ total=100,bound=100,dt=0.001,noutput=100
done
```

这里通过定义表示维纳过程的随机变量 `w` 来引入随机项。

XPPAUT 不能直接求解偏微分方程。然而，对于很多反应扩散方程，可以把空间变量离散化，得到一组常微分方程，再通过 XPPAUT 求解所得到的常微分方程。例如，考虑偏微分方程

\[
\begin{gathered}
\frac{\partial c}{\partial t}
=D\frac{\partial^2 c}{\partial x^2}-\lambda c
\qquad(0<x<1,\ t>0),\\[4pt]
c(x,0)=0,\\[4pt]
\frac{\partial c}{\partial t}(0,t)=\lambda c(0,t)+v,
\qquad c(1,t)=0.
\end{gathered}
\tag{3.4}
\]

按空间离散后，可以得到下面的常微分方程组：

\[
\begin{cases}
\dfrac{\mathrm{d}c_0}{\mathrm{d}t}=-\lambda c_0+v,\\[8pt]
\dfrac{\mathrm{d}c_i}{\mathrm{d}t}
=\dfrac{D}{h^2}(c_{i+1}-2c_i+c_{i-1})-\lambda c_i,
\qquad(1\leq i\leq n-1),\\[8pt]
c_n=0,\\[4pt]
c_i(0)=0\qquad(1\leq i\leq n-1).
\end{cases}
\tag{3.5}
\]

这里 \(h=1/n\) 为空间离散化的步长。原书给出下面的 ODE 文件来求解上述方程：

```text
dc0/dt=-lambda * c0 + v
dc[1..99]/dt=(D/h^2) * (c[j+1]-2*c[j]+c[j-1])-lambda*c[j]
init c[1..99]=0
par lambda=2.0,v=1.0,D=0.01,h=0.01,c100=0
@ total=100,dt=0.001,maxstor=5000000,noutput=1000
```

该文件的结束语句 `done` 印在下页顶部。

<a id="tr-082"></a>

【待核：TR-082；printed_page=179；scan_page=187；pdf_index_0=186；image=page-187.jpg；location=精修注记：；reason=精修注记：；status=OPEN】

**精修注记：**式（3.4）左边界的导数在扫描件中明确印为 \(\partial c/\partial t\)，本稿据此保留，未改作空间导数。式（3.5）及代码中的指标范围、初值行和 `c100=0` 也均按原书保留。

<!-- printed_page: 180; scan_page: 188; pdf_index_0: 187; image: page-188.jpg -->

上页空间离散方程对应 ODE 文件的末行为：

```text
done
```

## §3.2　运行和退出程序

建立上面的 ODE 文件 `eq1.ode` 后，在当前目录下的命令行输入：

```bash
xppaut eq1.ode
```

即可进入主程序界面，见图 3.1(a)。主程序界面上方有菜单栏 `ICs`、`BCs`、`Delay`、`Param`、`Eqns`、`Data`，分别可以设置初值、边值、时滞方程的初值、参数，以及查看方程和查看计算结果。界面左边栏也有菜单项，用来设置模拟的控制参数等；右边栏是结果显示区域。点击左边栏的菜单项 `Initialconds` → `(G)o`，以给定的初始条件求解方程。

**图 3.1（第 180 页）：“(a) XPPAUT 的主界面；(b) ICs 窗口；(c) BCs 窗口”。**

- 图 3.1(a) 显示主界面、左侧菜单和右侧绘图区。图中可辨识的左侧菜单依次为 `Initialconds`、`Continue`、`Nullcline`、`Dir.field/flow`、`Window/zoom`、`phAse space`、`Kinescope`、`Graphic stuff`、`nUmerics`、`File`、`Parameters`、`Erase`、`Makewindow`、`Text,etc`、`Sing pts`、`Viewaxes`、`Xi vs t`、`Restore`、`3d-params`、`Bndryval`；底部可见 `Clear screen`，下方还有三个标为 `Par/Var?` 的控制条及 `go` 按钮。
- 图 3.1(b) 的 ICs 窗口有 `Close`、`Ok`、`Default`、`Cancel`、`Go` 按钮，初值栏显示 `X` 为 `1`、`Y` 为 `0`。
- 图 3.1(c) 同样有 `Close`、`Ok`、`Default`、`Cancel`、`Go` 按钮，数值栏显示 `mu=-1`、`gamma=3`。
-

<a id="tr-083"></a>

【待核：TR-083；printed_page=180；scan_page=188；pdf_index_0=187；image=page-188.jpg；location=原书疑点：；reason=原书疑点：；status=OPEN】

**原书疑点：**图题将图 3.1(c) 称为“BCs 窗口”，但图内显示的是 `mu`、`gamma` 两个参数，正文也把 `Param` 说明为参数设置入口；本稿保留原图题，不据此改写为另一窗口名称。

还可以用以下命令，以后台运行的方式进行计算模拟：

```bash
xppaut -silent eq1.ode
```

计算机会调用 XPPAUT，按照 ODE 文件所给定的参数和初始条件求解上面的方程，并把结果保存在文件 `output.dat` 中。

原书指出，Linux 版本的 XPPAUT 在主程序窗口上没有退出菜单。为退出程序，需要选择 `File` → `Quit`，或者使用 `kill` 命令终止程序。

## §3.3　保存结果

可以选择保存数值结果或者图形。要保存数值结果，只需点击 `Data` → `Write`，然后在弹出的对话框中写上文件名；后续步骤见下页。

<!-- printed_page: 181; scan_page: 189; pdf_index_0: 188; image: page-189.jpg -->

接上节：在对话框中写好文件名后，点击 `OK` 即可。

还可以把主显示窗口的图形保存为 Postscript 文件格式，步骤如下：

1. 点击左边栏的 `Graphic Stuff` → `Postscript`。
2. 回答弹出对话框中的问题；原书说明一般不用修改，取缺省值即可，然后点击 `OK`。
3. 在下一个对话框中输入文件名，点击 `OK`。

## §3.4　相平面分析

XPPAUT 提供了方便的工具，可以对二阶微分方程进行相平面分析。例如，考虑如下 FitzHugh-Nagumo 方程：

\[
\begin{cases}
\dfrac{\mathrm{d}v}{\mathrm{d}t}
=Bv(v-\beta)(\delta-v)-Cw+I_m,\\[8pt]
\dfrac{\mathrm{d}w}{\mathrm{d}t}
=\varepsilon(v-\gamma w).
\end{cases}
\tag{3.6}
\]

建立以下 ODE 文件：

```text
# Fitzhugn-Nagumo equations (fhn.ode)
dv/dt=B * v * (v-beta) * (delta-v) - C * w + Im
dw/dt=epsilon * (v-gamma * w)
par Im=0,B=1,C=1,beta=0.1,delta=1,gamma=0.25,epsilon=0.1
@ p=v,yp=w,xlo=-0.25,xhi=1.25,ylo=-0.5,yhi=1,total=100
@ maxstor=10000
done
```

相平面分析的初始操作如下：

1. 运行命令 `xppaut fhn.ode`，打开主程序窗口。
2. 为显示系统的向量场，先选择主窗口的显示坐标轴。点击 `Viewaxes`，在弹出的窗口中把横坐标和纵坐标分别设置为 \(V\) 和 \(W\)，并设定坐标范围和显示名称，见图 3.2。
3. 点击 `Dir.field/flow` → `(D)irect Field`。此时在 `Command` 后显示格点的大小 `10`，直接按 `Enter` 确定，主显示窗口就显示出向量场，如图 3.3(a) 所示；实际图号见下页的图 3.3。

**图 3.2（第 181 页）：“设定显示坐标名称和范围”。** 图中为 `2D View` 窗口，字段依次显示：`*X-axis:V`、`*Y-axis:W`、`Xmin:-1.2`、`Ymin:-1.2`、`Xmax:1.2`、`Ymax:1.2`、`Xlabel:V`、`Ylabel:W`；底部按钮为 `Ok`、`Cancel`。这些图中数值按扫描件记录，不与同一页 ODE 文件中的 `xlo/xhi/ylo/yhi` 数值混同。

<!-- printed_page: 182; scan_page: 190; pdf_index_0: 189; image: page-190.jpg -->

**图 3.3（第 182 页）：“FitzHugn-Nagumo 方程的相平面分析”。** 图题拼写按原书保留。横轴为 \(V\)，纵轴为 \(W\)；横轴标示约从 \(-0.4\) 到 \(1.2\)，纵轴标示从 \(-1\) 到 \(0.8\)，边框还留有少量范围。图中同时显示向量场、不同初始条件对应的解曲线，以及两条零斜率线；解曲线呈环绕并趋近原点附近平衡点的形态。

还可以在相平面中画出不同初始条件所对应的解曲线：

1. 点击 `Initialconds` → `m(I)ce`，进入初始条件模拟模式。
2. 用鼠标在主窗口中点击初始位置，相应的解曲线就显示在主窗口中。
3. 点击不同的初始位置，可以得到一组解曲线，见图 3.3。
4. 按 `ESC` 退出初始条件模拟模式。
5. 点击 `Nullcline` → `New`，主窗口上显示两条曲线，分别对应两条零斜率线，即分别由 \(\mathrm{d}v/\mathrm{d}t=0\) 和 \(\mathrm{d}w/\mathrm{d}t=0\) 定义的曲线，见图 3.3。

还可以通过 XPPAUT 得到平衡点的位置和稳定性：点击 `Sign pts`，然后用鼠标在相平面的平衡点附近点击，XPPAUT 就会弹出窗口，显示平衡点的坐标和稳定性。

## §3.5　分岔分析

下面对上面的 FitzHugh-Nagumo 方程进行分岔分析。原书指出，当 \(I_m=0\) 时，方程有唯一的平衡点，没有稳定非平凡周期解；选择 \(I_m=1.5\) 求解方程，可以发现此时方程有周期解。下面用 XPPAUT 分析参数 \(I_m\) 改变时系统动力学行为的分岔。

从上面建立的 ODE 文件 `fhn.ode` 开始，运行 `xppaut fhn.ode`，打开主程序界面。XPPAUT 的分岔分析从稳定的平衡点开始。为得到稳定的平衡点，可以先通过上面介绍的平衡点稳定性工具得到稳定平衡点位置的近似值，再通过 `ICs` 输入初始值。点击 `Initialconds` → `(G)o` 求解方程，然后重复点击 `Initialconds` → `(L)ast` 几次。该命令的意思是以上次计算的最后结果作为初值继续求解，这样可以使初始值趋向于稳定的平衡点。然后点击 `File` → `Auto`，打开 AUTO 分析窗口，开始进行分岔分析。

分析 \(I_m\) 变化时的分岔情况，步骤如下：

1. 在 AUTO 窗口的 `Parameter` 窗口中，在 `Par1` 后面填上 `Im`。
2. 点击 `Axes` → `hI-lo`，设置坐标的显示范围。这里设定 `Y-axis` 为 `V`，并设置 `Xmin: -0.5`、`Ymin: -3`、`Xmax: 4`、`Ymax: 3`。
3. 点击 `Numerics`，设置参数的范围。这里有很多参数可以设置，最重要的是设置要分析的参数 \(I_m\) 的范围；后续设置见下页。

<!-- printed_page: 183; scan_page: 191; pdf_index_0: 190; image: page-191.jpg -->

接上页分岔分析步骤：

3. 在 `Numerics` 中设置 `Par Min: 0` 和 `par Max: 3.5`。
4. 现在开始分析系统的平衡态与参数的依赖关系。点击 `Run` → `Steady state`，可以在主窗口看到平衡点与参数 \(I_m\) 的依赖关系，还可以看到四个特殊标出的点，分别对应于开始、结束和两个 Hopf 分岔所对应的平衡点。
5. 点击 `Grab`，可以通过箭头键 `→` 和 `←`，在上面得到的分岔图上选择平衡点作为新的计算初始值。主窗口的图示下方显示当前所选定点的信息。原书给出的示例为：

   | Br | Pt | Ty | Lab | Im | B | norm | V | period |
   |---:|---:|:---:|---:|---:|---:|---:|---:|---:|
   | 1 | -6 | HB | 2 | 0.2505 | 1 | 0.2559 | 0.06207 | 19.93 |

   这里 `Lab` 表示在图中的标号，`0` 表示没有标示；`Ty` 表示类型，其中 `EP` 表示端点，原书正文写作 `HP` 表示 Hopf 分岔点；`Im` 和 `V` 分别表示对应的数值。

<a id="tr-084"></a>

【待核：TR-084；printed_page=183；scan_page=191；pdf_index_0=190；image=page-191.jpg；location=原书疑点：；reason=原书疑点：；status=PARTIAL】

**原书疑点：**示例表内的类型值为 `HB`，紧接着的正文却用 `HP` 解释 Hopf 分岔点。两种写法均按原书保留。

6. 移动游标到第二个点（Hopf 分岔）处，按 `Enter`，选作初始值进行分岔分析。
7. 点击 `Run`，在弹出的菜单中可以看到 `Periodic` 这一项。点击后就开始进行周期解的分岔分析，主窗口显示周期解所对应的最大值和最小值，见图 3.4。可以通过 AUTO 窗口的 `File` → `Postscript` 保存上面所得到的结果。

   需要注意，在分岔分析的过程中，初始值和参数的值都随时在改变。因此，如果希望重新开始进行分析，需要从主窗口的 `ICs` 和 `Param` 窗口选定 `Default`，重置所有参数的值，然后重复上面的步骤。

**图 3.4（第 183 页）：“FitzHugn-Nagumo 方程的分岔图”。** 图题拼写按原书保留。横轴为 \(I_m\)，显示范围约为 \(-0.5\) 到 \(4\)；纵轴为 \(V\)，显示范围为 \(-3\) 到 \(3\)。细实线表示平衡点随 \(I_m\) 的变化；两个 Hopf 点之间以粗点线形成闭合分支，表示周期解的最大值和最小值。图中闭合分支大致位于 \(I_m\approx0.25\) 与 \(I_m\approx2.5\) 之间，其上支约为 \(V=1\) 附近、下支约为 \(V=0\) 以下。

## §3.6　通过脚本语言运行 XPPAUT

上面介绍了通过主程序界面运行 XPPAUT。这种方法的优点是可以很快看到计算结果，但缺点是，当需要考虑参数改变时解的状态的改变，以及对解作后续分析时并不方便，因为必须逐次改变参数的值，然后保存计算结果。通过脚本语言可以很容易地自动完成这些过程。

例如，在上面的 FitzHugh-Nagumo 方程分析中，如果要把对应于不同 \(I_m\) 值的情况下系统的解保存下来，可以按下面的过程进行。

首先建立如下 ODE 文件 `fhn2.ode`：

```text
# Fitzhugn-Nagumo equations (fhn2.ode)
dv/dt=B * v * (v-beta) * (delta-v) - C * w + Im
dw/dt=epsilon * (v-gamma * w)
```

<!-- printed_page: 184; scan_page: 192; pdf_index_0: 191; image: page-192.jpg -->

接上页 `fhn2.ode`：

```text
par B=1,C=1,beta=0.1,delta=1,gamma=0.25,epsilon=0.1
par Im=xxx
@ p=v,yp=w,xlo=-0.25,xhi=1.25,ylo=-0.5,yhi=1,total=100
@ maxstor=10000
done
```

然后建立一个文件 `Im_to_use`，保存拟使用的参数 \(I_m\) 的值。例如，如果考虑 \(0<I_m<3.5\)、步长为 \(0.1\) 的情况，该文件有格式：

```text
0
0.1
0.2
...
```

原书说明，使用 Matlab 或者免费软件 Octave 很容易产生这样的文件。

建立脚本文件 `run.csh` 如下，代码按扫描件转录：

```bash
#!/bin/bash -f
pars = `cat Im_to_use`
((count = 1))
if [[ -f Im.dat ]]
then
    rm -f Im.dat
fi
touch Im.dat
for par in $pars
do
    echo " $count  $par">>Im.dat
    sed "s/par = xxx/par = $par/g" fhn2.ode>eq_temp.ode
    xppaut -silent eq_temp.ode
    mv output.dat output/output - $count.dat
    ((count ++))
done
rm eq_temp.ode
```

运行命令：

```bash
chmod a+x run.csh
```

把 `run.csh` 的属性设为可执行。再用命令：

```bash
mkdir output
```

建立 `output` 目录；运行脚本命令见下页。

<a id="tr-085"></a>

【待核：TR-085；printed_page=184；scan_page=192；pdf_index_0=191；image=page-192.jpg；location=书页 184—185 run.csh 脚本；reason=书页 184—185 run.csh 脚本；status=PARTIAL】

**精修注记／原书疑点：**以上脚本不擅自改写为可执行修正版。扫描件中的 `pars = \`cat Im_to_use\`` 在等号两侧留有空格；`sed` 的匹配文本印为 `par = xxx`，而前面的 ODE 行印为 `par Im=xxx`；`mv` 行中的输出路径印为 `output/output - $count.dat`，连字符两侧有空格。上述写法均与通常的脚本写法或前后文存在不一致，需与原书或作者源代码核对后才能另作校正。

<!-- printed_page: 185; scan_page: 193; pdf_index_0: 192; image: page-193.jpg -->

建立 `output` 目录后，运行：

```bash
./run.csh
```

就可以开始运行脚本程序了。

该脚本程序先从 `Im_to_use` 读入参数值，然后逐一采用这些参数运行程序求解方程，结果保存在 `output` 目录中。`output` 目录中有很多文件，命名为 `output-1.dat`、`output-2.dat` 等，这里的数字 `1`、`2` 表示编号。每个编号对应的参数 \(I_m\) 的数值保存在文件 `Im.dat` 中。

原书说明，这里只是给出了用脚本控制 XPPAUT 的一个例子；熟悉脚本语言的读者还可以根据需要建立更加复杂的控制流程。
---

## 提取记录
### 结构化覆盖统计

```yaml
source_file: working/lei_full/appendix_c.md
registry: transcription_issues.json
printed_page_range: "177-185"
scan_page_range: "185-193"
pdf_index_0_range: "184-192"
printed_page_count: 9
page_marker_count: 9
numbered_formula_count: 6
figure_count: 4
table_count: 1
exercise_count: 0
issue_count: 5
independent_visual_review: PARTIAL_2_OF_5
text_structure_status: VERIFIED
```

- **分配范围：**印刷书页 177—185，对应 `source/book_pages/page-185.jpg`—`page-193.jpg`。
- **实际覆盖范围：**已逐页读取并提取全部 9 页，页图范围与分配范围一致；包括附录引言、§3.1—§3.6、全部代码、命令、菜单与按钮、操作步骤和图中可辨识信息。
- **公式完整性：**式（3.1）—（3.6）均已保留原式号和扫描件内容，未以独立校验结果替代原式。
- **图表完整性：**图 3.1—图 3.4 均已记录编号、原图题、所在页和主要可读内容；第 183 页分岔选点信息表已逐项转录。无表格编号或习题。
- **原书疑点：**式（3.2）与 `eq2.ode` 的平方项不一致；式（3.4）左边界印作时间偏导；图 3.1(c) 图题与图内参数栏不一致；分岔示例表中的 `HB` 与正文解释的 `HP` 不一致；`run.csh` 的赋值、`sed` 匹配文本和 `mv` 输出路径存在前述不一致。
- **待核清单：**正文、公式、代码及主要图注均可辨读，无因扫描不清而留出的内容性待核项。若后续需要生成可直接运行的脚本或与当前软件版本适配的操作说明，应另行人工核对原书疑点，不应把本提取稿中的历史操作直接视为当前可用性结论。
