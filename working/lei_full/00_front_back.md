# 《系统生物学——建模，分析，模拟》前置与后置材料

<!-- front_page: 内容提要; printed_page: null; scan_page: 1; pdf_index_0: 0; image: page-001.jpg -->

## 内容提要

系统生物学是综合了生物、物理和数学等学科在内的交叉学科。本书是系统生物学的入门教材，结合作者近年的研究工作和国外一些新的研究进展，介绍系统生物学这门新兴学科的研究对象和方法，尽量去繁就简，重点介绍对复杂的生物过程建立数学模型的方法，并介绍相关的分析和模拟方法。涉及基因表达、基因调控、生物振荡、状态切换、形态发生素梯度浓度、造血系统和霍奇金—赫胥黎方程（Hodgkin-Huxley equation）等生物学知识和随机过程、常微分方程、偏微分方程、时滞微分方程、随机微分方程、分岔分析等数学内容。

适用于生物、医学、数学、物理、化学、生物信息学、生物物理学等方向的学生、教师和相关研究人员。

<!-- front_page: 前言-1; printed_page: null; scan_page: 2; pdf_index_0: 1; image: page-002.jpg -->

## 前言

在 20 世纪，生物学的研究内容和方法经历了由宏观到微观的发展过程，由形态及表型的描述逐步到生物体内的各种分子及其功能的动态演变。20 世纪 50 年代克里克（F. Crick）和沃森（J. Watson）发现 DNA 的双螺旋结构，开启了分子生物学时代；从 70 年代起出现的基因工程技术加速了分子生物学的发展；1990 年人类基因组计划开启了生命科学的新时代；2003 年完成了人类及一些模式生物的基因测序工作，把生物学带入了系统生物学的时代。根据美国科学院院士、首个系统生物学研究中心的创建者之一胡德（L. Hood）博士的定义，系统生物学是研究一个生物系统中所有的组成部分的构成，以及在特定的条件下这些组成部分相互关系的学科。

系统生物学的一个显著特点是其“系统”性。所有生物现象，例如糖分子的代谢、人体心脏的跳动、对入侵病毒的免疫响应等等，都是复杂系统的综合行为的结果。因此，为了了解这些复杂系统，我们必须把生物系统作为一个整体来研究，而不仅仅把研究重点放在单个的基因、蛋白质或者器官上。在对生物系统的研究的过程中，仅通过实验方法很难了解复杂系统的行为。而通过建立数学模型和计算机模拟的方法是了解复杂系统的行为，特别是某些动力学性质的重要手段，也是当前系统生物学的主要研究方法之一。

作者于 2004—2005 年期间分别访问了美国加州大学尔湾分校（UC Irvine）数学系和加拿大麦吉尔大学（McGill University）生理学系非线性动力学中心，开始从事系统生物学的研究工作。从 2006 起作者在清华大学开设系统生物学选修课程以介绍自己所学习到的相关内容和研究方法。本书作为这门课程的参考资料，主要目的是向读者介绍系统生物学这门新兴学科的研究对象和方法。本书的主要内容结合作者的学习体会，从一个数学工作者的背景来介绍相关的生物学知识，尽量去繁就简，重点介绍对复杂的生物过程建立数学模型的过程，并介绍相关的分析和模拟方法。每个看似简单的生物学过程，例如基因表达等，实际上都是非常复杂的过程。本书在对生物学过程的介绍中尽量避免烦琐的过程描述和专业术语，而把重点放在生物学过程基本原理和数学的描述上。这样的介绍更加突出建模的方法，而会略去一些细节的描述。如果读者希望了解详细的生物学过程，建议读者参考专门的生物学方面的参考书。另一方面，本书在介绍数学方

<!-- front_page: 前言-2; printed_page: null; scan_page: 3; pdf_index_0: 2; image: page-003.jpg -->

法时也有别于普通的数学参考书。在本书中将不会建立成体系的逻辑严密的数学理论，而是根据实际问题的需要介绍模型的分析方法。对相关数学理论感兴趣的读者请参考专业文献。

本书的内容一共包括六章。第 1 章将介绍生物化学反应的数学描述。在分子生物学中，特别是基因调控和蛋白质相互作用等生物学过程，都可以分解为大量生化反应所组成的复杂系统。这一章中所介绍的相关数学描述方法是后面建立数学模型的基础。从第 2 章到第 5 章将按照从小到大的尺度介绍几类生物学问题，从问题出发介绍相关的数学分析方法。第 2 章主要介绍基因表达的数学描述。基因表达是生物系统的最基本过程。这一章将主要介绍基因表达的过程和相应的数学描述，重点了解基因表达过程中的随机性。第 3 章介绍几种基因调控关系的数学模型的建立和分析，包括双稳态、状态切换、生物振荡等。第 4 章介绍形态发生素浓度梯度形成的数学模型。形态发生素是发育生物学的重要概念，其浓度梯度的形成对于胚胎的发育至关重要。这一章介绍通过反应扩散方程建立描述形态发生素浓度梯度形成的数学模型。第 5 章介绍造血系统的数学模型的建立，参数估计与相关的分析方法，为研究动态血液病的致病机制建立基础。第 6 章介绍霍奇金—赫胥黎方程的建立。霍奇金—赫胥黎方程的建立是在生命科学领域实验与数学方法相结合的最成功典范之一。这一章将回顾霍奇金（A. L. Hodgkin）和赫胥黎（A. F. Huxley）的部分工作，沿着这两位大师揭开细胞兴奋性之谜的道路，在实验与理论相结合的过程中介绍建立霍奇金—赫胥黎方程的过程。

本书涉及的内容比较广，各章节的内容相对比较独立。建议读者在阅读时遇到不熟悉的内容可以大胆跳过，而需要理解详细过程时参考相关的专业文献。

本书的内容是在作者为清华大学研究生和高年级本科生开设系统生物学课程的教学讲稿的基础上修订而成。由于国内相关的教材非常缺乏，作者在开设本课程的过程中需要查阅很多文献资料。其中有些资料来源于最新发表的论文，还包含一些最新研究成果。书中的大部分公式都可以在有关的文献中找到，作者也重新绘制了相关的插图。限于作者水平，难免有不当或疏漏之处，恳切希望得到批评指正。

本书的相关内容还曾经在东北师范大学、哈尔滨工业大学、华南师范大学、北京师范大学、中山大学做过讲学。在此感谢所有听过我的课的学生，感谢范猛教授、刘胜强教授、翁佩萱教授、黎雄教授、袁荣教授和周天寿教授等的邀请。本课程的开设和讲义的编写还得到清华大学周培源应用数学研究中心的谢定裕、章梅荣、雍稳安、孙卫涛和来月英等同事的支持和帮助，在此深表谢意。最后，在本书即将出版之际，我对清华大学周培源应用数学研究中心名誉主任林家翘教

<!-- front_page: 前言-3; printed_page: null; scan_page: 4; pdf_index_0: 3; image: page-004.jpg -->

授致以真切的感谢。是林家翘教授的指导和鼓励使我从一名数学工作者走上系统生物学的研究道路的。林家翘教授对科学执着的追求和严谨的态度深深地影响着我此后的研究工作。

本书的部分研究内容得到自然科学基金（NSFC，10601029）和留学回国人员启动基金的资助，在此表示感谢。

最后感谢妻子和女儿对我的支持和帮助。没有她们的支持我不可能顺利完成对加州大学尔湾分校和麦吉尔大学的访问，开始对系统生物学的研究工作。

北京清华园  
2010 年 3 月

<!-- front_page: 目录-1; printed_page: null; scan_page: 5; pdf_index_0: 4; image: page-005.jpg -->

## 目录

- 第 1 章　生物化学反应的数学描述 …… 1
  - §1.1　生化反应系统 …… 1
  - §1.2　化学主方程 …… 3
    - 1.2.1　方程的建立 …… 3
    - 1.2.2　方程的性质 …… 4
    - 1.2.3　吉莱斯皮算法 …… 6
  - §1.3　化学速率方程 …… 8
    - 1.3.1　方程的建立 …… 8
    - 1.3.2　涨落耗散定理 …… 10
  - §1.4　化学朗之万方程 …… 13
    - 1.4.1　方程的建立 …… 13
    - 1.4.2　随机积分的简单讨论 …… 17
    - 1.4.3　$\tau$ 跳跃算法 …… 18
  - §1.5　福克尔—普朗克方程 …… 19
  - §1.6　反应速率随时间变化的生化反应系统 …… 20
    - 1.6.1　外部噪声干扰下的反应速率 …… 21
    - 1.6.2　推广的化学朗之万方程 …… 22
    - 1.6.3　伊藤积分与斯特拉托诺维奇积分 …… 23
    - 1.6.4　有色噪声 …… 24
  - §1.7　小结 …… 24
  - 习题 …… 25
- 第 2 章　基因表达的数学描述 …… 27
  - §2.1　遗传信息的传递与基因表达 …… 27
  - §2.2　基因表达的内蕴随机性 …… 29
    - 2.2.1　模型的建立 …… 29
    - 2.2.2　平衡态 …… 30
    - 2.2.3　静态涨落 …… 31
    - 2.2.4　内蕴随机效应 …… 33
  - §2.3　基因表达中的外部噪声 …… 34
    - 2.3.1　模型的建立 …… 35

<!-- front_page: 目录-2; printed_page: null; scan_page: 6; pdf_index_0: 5; image: page-006.jpg -->

    - 2.3.2　平衡态 …… 37
    - 2.3.3　静态涨落 …… 38
    - 2.3.4　外部噪声对基因表达的影响 …… 40
  - §2.4　小结 …… 42
  - 习题 …… 43
- 第 3 章　基因调控的数学模型 …… 44
  - §3.1　数学基础 …… 45
    - 3.1.1　尺度分析 …… 45
    - 3.1.2　米氏函数和希尔函数 …… 49
    - 3.1.3　洛姆周期图 …… 54
  - §3.2　正反馈调控与双稳态 …… 55
    - 3.2.1　乳糖操纵子 …… 56
    - 3.2.2　数学模型 …… 57
    - 3.2.3　平衡态分析 …… 58
  - §3.3　噪声与细胞状态的切换 …… 60
    - 3.3.1　乳糖操纵子基因的状态切换 …… 60
    - 3.3.2　$\lambda$ 噬菌体阻抑物基因的表达调控 …… 62
    - 3.3.3　内部噪声诱导的状态切换 …… 68
  - §3.4　负反馈调控和生物振荡 …… 71
    - 3.4.1　阿特金森振子 …… 72
    - 3.4.2　随机激励振子 …… 76
    - 3.4.3　带时滞的负反馈调控 …… 82
    - 3.4.4　节律振荡 …… 85
  - §3.5　小结 …… 95
  - 习题 …… 97
- 第 4 章　信号分子浓度梯度形成的数学模型 …… 98
  - §4.1　反应扩散方程的建立和模拟 …… 98
    - 4.1.1　一维守恒率方程 …… 98
    - 4.1.2　流的不同形式 …… 99
    - 4.1.3　初边值条件 …… 100
    - 4.1.4　高维守恒率方程 …… 101
    - 4.1.5　反应扩散方程的数值解 …… 102
  - §4.2　形态发生素与胚胎的发育 …… 103
    - 4.2.1　形态发生素 …… 103
    - 4.2.2　Decapentaplegic 与果蝇翅膀的发育 …… 104
  - §4.3　形态发生素的扩散与数学模型的建立 …… 105
    - 4.3.1　模型 A：自由扩散和与受体的结合 …… 106

<!-- front_page: 目录-3; printed_page: null; scan_page: 7; pdf_index_0: 6; image: page-007.jpg -->

    - 4.3.2　模型 B：自由扩散，与受体结合，信号分子的降解 …… 108
    - 4.3.3　模型 C：配体与受体的结合和离解，通过复合体的扩散 …… 114
  - §4.4　小结 …… 116
  - 习题 …… 117
- 第 5 章　造血系统的数学模型 …… 119
  - §5.1　一些数据 …… 119
  - §5.2　造血干细胞数量变化的数学模型 …… 120
    - 5.2.1　细胞周期与休眠期 …… 120
    - 5.2.2　数学模型的建立 …… 121
    - 5.2.3　反馈调控函数 …… 123
    - 5.2.4　参数估计 …… 125
  - §5.3　干细胞模型的动力学分析 …… 128
    - 5.3.1　无量纲化方程 …… 129
    - 5.3.2　平衡态分析 …… 129
  - §5.4　周期性白细胞减少症的动力学模型 …… 131
    - 5.4.1　模型介绍 …… 132
    - 5.4.2　参数估计 …… 133
    - 5.4.3　平衡点的存在性 …… 134
    - 5.4.4　平衡点稳定性与分岔分析 …… 135
    - 5.4.5　粒细胞集落刺激因子治疗 …… 137
  - §5.5　小结 …… 138
  - 习题 …… 139
- 第 6 章　霍奇金—赫胥黎方程 …… 141
  - §6.1　离子通道与能斯特方程 …… 141
  - §6.2　细胞膜模型 …… 143
  - §6.3　离子通道的门控机制 …… 145
    - 6.3.1　门控机制的数学描述 …… 145
    - 6.3.2　莫里斯—莱卡尔模型 …… 147
  - §6.4　霍奇金—赫胥黎方程 …… 148
    - 6.4.1　实验结果 …… 149
    - 6.4.2　离子通道的门控假设 …… 149
    - 6.4.3　方程的建立 …… 150
  - §6.5　电缆方程和神经网络动力学方程 …… 153
    - 6.5.1　电缆方程 …… 153
    - 6.5.2　神经网络动力学方程 …… 155
  - §6.6　小结 …… 155
  - 习题 …… 156

<!-- front_page: 目录-4; printed_page: null; scan_page: 8; pdf_index_0: 7; image: page-008.jpg -->

- 附录 A　常微分方程 …… 158
  - §1.1　常微分方程模型 …… 158
  - §1.2　二阶微分方程 …… 160
  - §1.3　二阶常微分方程边值问题的数学基础 …… 161
- 附录 B　随机微分方程 …… 168
  - §2.1　随机微分方程与随机积分 …… 168
  - §2.2　伊藤公式 …… 170
  - §2.3　福克尔—普朗克方程 …… 171
  - §2.4　随机微分方程数值方法 …… 174
    - 2.4.1　1.0 阶差分格式 …… 174
    - 2.4.2　玛尔萨利亚随机数发生器 …… 175
- 附录 C　XPPAUT 软件使用介绍 …… 177
  - §3.1　建立 ODE 文件 …… 177
  - §3.2　运行和退出程序 …… 180
  - §3.3　保存结果 …… 180
  - §3.4　相平面分析 …… 181
  - §3.5　分岔分析 …… 182
  - §3.6　通过脚本语言运行 XPPAUT …… 183
- 参考文献 …… 186
- 索引 …… 193

<!-- printed_page: 186; scan_page: 194; pdf_index_0: 193; image: page-194.jpg -->

## 参考文献

[1] Abkowitz J, Holly R, Hammond W. Cyclic hematopoiesis in dogs: studies of erythroid burst forming cells confirm an early stem cell defect. Exp Hematol, 1988, 16: 941–945.

[2] Abkowitz J, Catlin S, Guttorp P. Evident that haematopoiesis may be a stochastic process in vivo. Nature Med, 1996, 2: 190–197.

[3] Abkowitz J, Golinelli D, Harrison D, et al. The in vivo kinetics of murine hemopoietic stem cells. Blood, 2000, 96: 3399–3405.

[4] Affolter M, Basler K. The Decapentaplegic morphogen gradient: from pattern formation to growth regulation. Nat Rev Genet, 2007, 8: 663–674.

[5] Akbarzadeh S, Ward A C, McPhee D O M, et al. Tyrosine residues of the granulocyte colony-stimulating factor receptor transmit proliferation and differentiation signals in murine bone marrow cells. Blood, 2002, 99: 879–887.

[6] Alon U. An Introduction to Systems Biology, Design Principles of Biological Circuits. Chapman & Hall/CRC. London. 2006.

[7] Anderson D H. Compartmental Modeling and Tracer Kinetics. Berlin: Springer-Verlag, 1983.

[8] Atkinson M R, Savageau M A, Myers J T, et al. Development of genetic circuitry exhibiting toggle switch or oscillatory behavior in Escherichia coli. Cell, 2003, 113: 597–607.

[9] Belenkaya T Y, Han C, Yan D, et al. Drosophila Dpp morphogen movement is independent of dynaminmediated endocytosis but regulated by the glypican members of heparan sulfate proteoglycans. Cell, 2004, 119: 231–244.

[10] Bernard S, Bélair J, Mackey M C. Oscillations in cyclical neutropenia: new evidence based on mathematical modeling. J Theor Biol, 2003, 223: 283–298.

[11] Beutler E, Lichtman M A, Coller B S, et al. Williams Hematology. New York: McGraw-Hill, 1995.

[12] Bollenbach T, Kruse K, Pantazis P, et al. Robust formation of morphogen gradients. Phys Rev Lett, 2005, 94: 018103.

[13] Bollenbach T, Pantazis P, Kicheva A, et al. Precision of the Dpp gradient. Development, 2008, 135: 1137–1146.

[14] Boggs D, Boggs S, Saxe D, et al. Hematopoietic stem cells with high proliferative potential: assay of their concentration in marrow by the frequency and duration of

<!-- printed_page: 187; scan_page: 195; pdf_index_0: 194; image: page-195.jpg -->

（上接 [14]）cure of W/Wv mice. J Clin Invest, 1982, 70: 242–253.

[15] Bradford G, Williams B, Rossi R, et al. Quiescence, cycling, and turnover in the primitive haematopoietic stem cell compartment. Exper Hematol, 1997, 25: 445–453.

[16] Byrne J H, Roberts J L. (Edited). From Molecules to Networks: An Introduction to Cellular and Molecular Neuroscience. New York: Elsevier, 2004. 北京：科学出版社，2005.

[17] Campbell G, Tomlinson A. Transducing the Dpp morphogen gradient in the wing of Drosophila: regulation of Dpp targets by brinker. Cell, 1999, 96: 553–562.

[18] Cheshier S, Morrison S, Liao X, et al. In vivo proliferation and cell cycle kinetics of long term self renewing haematopoietic stem cells. Proc Natl Acad Sci USA, 1999, 96: 3120–3125.

[19] Colijn C, Mackey M C. A mathematical model of hematopoiesis – I. Periodic chronic myelogenous leukemia. J Theor Biol, 2005, 237: 117–132.

[20] Colijn C, Mackey M C. A mathematical model of hematopoiesis – II. Cyclical neutropenia. J Theor Biol, 2005, 237: 133–146.

[21] Colijn C, Mackey M C. Bifurcation and bistabilify in a model of hematopoietic regulation. SIAM J Appl Dyn Syst, 2007, 2: 378–394.

[22] Colijn C, Foley C, Mackey M C. G—CSF treatment of canine cyclical neutropeina: A comprehensive mathematical model. Exp Hematol, 2007, 37: 898–907.

[23] Crozatier M, Glise B, Vincent A. Patterns in evolution: veins of the Drosophila wing. Trend Gene, 2004, 20: 498–505.

[24] Dancey J T, Deubelbeiss K A, Harker L A, et al. Neutrophil kinetics in man. J Clin Invest, 1976, 58: 705–715.

[25] Deubelbeiss K A, Dancey J T, Harker L A, et al. Neutrophil kinetics in the dog. J Clin Invest, 1975, 55: 833–839.

[26] Dyson S, Gurdon J B. The interpretation of position in a morphogen gradient as revealed by occupancy of activin receptors. Cell, 1998, 93: 557–568.

[27] Entchev E V, Schwabedissen A, Gonzalez-Gaitan M. Gradient formation of the TGF-β homolog Dpp. Cell, 2000, 103: 981–991.

[28] Fall C, Marland E, Wagner J, et al. Computational Cell Biology. New York: Springer, 2005.

[29] Fung E, Wong W W, Suen J K, et al. A synthetic gene-metabolic oscillator. Nature, 2005, 435: 118–122.

[30] Foley C, Mackey M C. Cost-effective G—CSF therapy strategies for cyclical neutropenia: Mathematical modelling based hypotheses. J Theor Biol, 2006, 238: 754–763.

[31] Forger D B, Peskin C S. A detailed predictive model of the mammalian circadian clock. Proc Natl Acad Sci USA, 2003, 100: 4806–4811.

<!-- printed_page: 188; scan_page: 196; pdf_index_0: 195; image: page-196.jpg -->

[32] Forger D B, Peskin C S. Stochastic simulation of the mammalian circadian clock, Proc Natl Acad Sci USA, 2005, 102: 321–324.

[33] Gillespie D T. Exact stochastic simulation of coupled chemical reactions. J Phys Chem, 1977, 81: 2340–2361.

[34] Gillespie D T. The chemical Langevin equation. J Chem Phys, 2000, 113: 297–306.

[35] Gillespie D T. The chemical Langevin and Fokker-Planck equations for the reversible isomerization reaction. J Phys Chem A, 2002, 106: 5063–5071.

[36] Golding I, Paulsson J, Zawilski S M, et al. Real-time kinetics of gene activity in individual bacteria. Cell, 2005, 123: 1025–1036.

[37] Gurdon J B, Dyson S, St Johnston D. Cell's perception of position in a concentration gradient. Cell, 1998, 95: 159–162.

[38] Gurdon J B, Bourillot P Y. Morphogen gradient interpretation. Nature, 2001, 413: 797–803.

[39] Haurie C, Person R, Dale D C, et al. Modeling complex neutrophil dynamics in the grey collie. J Theor Biol, 2000, 205: 505–519.

[40] Hodgkin A L, Huxley A F. Currents carried by sodium and potassium ions through the membrane of the giant axon of Loligo. J Physiol, 1952, 116: 449–472.

[41] Hodgkin A L, Huxley A F. The components of membrane conductance in the giant axon of Loligo. J Physiol, 1952, 116: 473–496.

[42] Hodgkin A L, Huxley A F. The dual effect of membrane potential on sodium conductance in the giant axon of Loligo. J Physiol, 1952, 116: 497–506.

[43] Hodgkin A L, Huxley A F. A quantitative description of membrane current and its application to conduction and excitation in nerve. J Physiol, 1952, 117: 500–544.

[44] Hodgkin A L, Huxley A F. A quantitative description of membrane current and its application to conduction and excitation in nerve. Bull Math Biol, 1990, 52: 25–71.

[45] Hodgkin A L, Huxley A F, Katz B. Measurements of currentvoltage relations in the membrane of the giant axon of Loligo. J Physiol, 1952, 116: 424–448.

[46] Hasty J, Pradines J, Dolnik M, et al. Noise-based switches and amplifiers for gene expression. Proc Natl Acad Sci USA, 2000, 97: 2075–2080.

[47] Hearon J Z. The kinetics of linear systems with special reference to periodic reactions. Bull Math Biophys, 1953, 15: 121–141.

[48] Huang K. Statistical Mechanics. New York: John Wiley & Sons, 1963.

[49] Hale J. Theory of Functional Differential Equations. Berlin: Springer-Verlag, 1977.

[50] Jazwinska A, Kirov N, Wieschaus E, et al. The Drosophila gene brinker reveals a novel mechanism of Dpp target gene regulation. Cell, 1999, 96: 563–573.

<!-- printed_page: 189; scan_page: 197; pdf_index_0: 196; image: page-197.jpg -->

[51] Kerszberg M, Wolpert L. Mechanisms for positional signalling by morphogen transport: a theoretical study. J Theor Biol, 1998, 191: 103–114.

[52] Klein T, Arias A M. The vestigial gene product provides a molecular context for the interpretation of signals during the development of the wing in Drosophila. Development, 1999, 126: 913–925.

[53] Lander A D, Nie Q, Wan F Y M. Do morphogen gradients arise by diffusion? Dev Cell, 2002, 2: 785–796.

[54] Lander A D. Morpheus unbound: Reimagining the morphogen gradient. Cell, 2007, 128: 245–256.

[55] Lander A D, Nie Q, Wan F Y M. Membrane-associated non-receptors and morphogen gradients. Bull Math Biol, 2007, 69: 33–54.

[56] Luenberger D G. Introduction to Dynamic Systems. New York: John Wiley and Sons, 1979.

[57] Kim J, Johnson K, Chen H J, et al. Drosophila Mad binds to DNA and directly mediates activation of vestigial by Decapentaplegic. Nature, 1997, 388: 304–308.

[58] Kloeden P E, Platen E. Numerical Solution of Stochastic Differential Equations. New York: Springer-Verlag, 1992.

[59] Leach A R. Molecular modelling, principles and applications. Harlow: Longman, 1996.

[60] Lei J. Stochasticity in single gene expression with both intrinsic noise and fluctuation in kinetic parameters. J Theor Biol, 2009, 256: 485–492.

[61] Lei J, He G, Liu H, et al. A delay model for noise-induced bidirectional switching. Nonlinearity, 2009, 22: 2845–2859.

[62] Lei J, Mackey M. Stochastic differential delay equation, moment stability, and application to hematopoietic stem cell regulation system. SIAM J Appl Math, 2007, 67: 387–407.

[63] Lei J, Song Y. Mathematical model of the formation of morphogen gradients through membrane-associated non-receptors. Bull Math Biol, 2010, 72: 805–829.

[64] Lewis E B. A gene complex controlling segmentation in Drosophila. Nature, 1978, 276: 565–570.

[65] Lipshtat A, Loinger A, Balaban N Q, et al. Genetic toggle switch without cooperative binding. Phy Rev Lett, 2006, 96: 188101.

[66] Lomb N R. Least frequency analysis of unequally spaced data. Astrophys Space Sci, 1976, 39: 447.

[67] Lotem J, Sachs L. In vivo control of differentiation of myeloid leukemic cells by recombinant granulocyte-macrophage colony-stimulating factor and interleukin 3. Blood, 1988, 71: 375–382.

[68] Huang G, Wang H, Chou S, et al. Bistable expression of WOR1, a master regulator of white-opaque switching in Candida albicans. Proc Natl Acad Sci USA,

<!-- printed_page: 190; scan_page: 198; pdf_index_0: 197; image: page-198.jpg -->

（上接 [68]）2006, 103: 12813–12818.

[69] Mackey M C. Cell kinetic status of haematopoietic stem cells. Cell Prolif, 2001, 34: 71–83.

[70] Mahaffy J M, Bélair J, Mackey M C. Hematopoietic model with moving boundary condition and state dependent delay: application in erythropoiesis. J Theor Biol, 1998, 190: 135–146.

[71] Marsaglia G, Zaman A, Tsang W W. Towards a universal random number generator. Stat Prob Lett, 1990, 8: 35–39.

[72] Mckinstry W J, Li C L, Rasko J E, et al. Cytokine receptor expression on hematopoietic stem and progenitor cells. Blood, 1997, 89: 65–71.

[73] Micklem H, Lennon J, Ansell J, et al. Numbers and dispersion of repopulating hematopoietic cell clones in radiation chimeras as functions of injected cell dose. Exp Hematol, 1987, 15(3): 251–257.

[74] Morimura S, Maves L, Chen Y, et al. Decapentaplegic overexpression affects Drosophila wing and leg imaginal disc development and wingless expression. Dev Biol, 1996, 177: 136–151.

[75] Moser M, Campbell G. Generating and interpreting the Brinker gradient in the Drosophila wing. Dev Biol, 2005, 286: 647–658.

[76] Muller B, Hartmann B, Pyrowolakis G, et al. Conversion of an extracellular Dpp/BMP morphogen gradient into an inverse transcriptional gradient. Cell, 2003, 113: 221–233.

[77] Newfeld S J, Mehra A, Singer M A, et al. Mothers against dpp participates in a DPP/TGF-beta responsive serine-threonine kinase signal transduction cascade. Development, 1997, 124: 3167–3176.

[78] Nusslein-Volhard C, Wieshaus E. Mutations affecting segment number and polarity in Drosophila. Nature, 1980, 287: 795–801.

[79] Novak J P, Necas E. Proliferation differentiation pathways of murine haematopoiesis: correlation of lineage fluxes. Cell Prolif, 1994, 27: 597–633.

[80] Okamura H. Clock genes in cell clocks: roles, actions, and mysteries. J Biol Rhy, 2004, 19: 388–399.

[81] Øksendal B. Stochastic Differential Equations. New York: Springer-Verlag, 2005.

[82] Ozbudak E M, Thattai M, Kurtser I, et al. Regulation of noise in the expression of a single gene. Nat Genet, 2002, 31: 69–73.

[83] Ozbudak E M, Thattai M, Lim H N, et al. Multistability in the lactose utilization network of Escherichia coli. Nature, 2004, 427: 737–740.

[84] Pfeiffer S, Vincent J P. Signalling at a distance: transport of Wingless in the embryonic epidermis of Drosophila. Semin Cell Dev Biol, 1999, 10: 303–309.

[85] Podos S D, Ferguson E L. Morphogen gradients: new insights from Dpp. Trends Genet, 1999, 15: 396–402.

<!-- printed_page: 191; scan_page: 199; pdf_index_0: 198; image: page-199.jpg -->

[86] Renardy M, Rogers R C. An Introduction to Partial Differential Equation. Berlin: Springer, 2004.

[87] Santillan M, Mahaffy J, Bélair J, et al. Regulation of platelet productin: the normal response to perturbation and cyclical platelet disease. J Theor Biol, 2000, 206: 585–603.

[88] Scargle J D. Studies in astronomical time series analysis II. Statistical aspects of spectral analysis of unevenly sampled data. Astrophysical Journal, 1982, 263: 835–853.

[89] olde Scheper T, Klinkenberg D, Pennartz C, et al. A mathematical model for the intracellular circadian rhythm generator. J Neurosci, 1999, 19: 40–47.

[90] Shahrezaei V, Ollivier J, Swain P. Colored extrinsic fluctuations and stochastic gene expression. Molecular Systems Biology, 2008, 4: 1–9.

[91] Shahrezaei V, Swain P. Analytical distributions for stochastic gene expression. Proc Natl Acad Sci USA, 2009, 105: 17256–17261.

[92] Stratonovich R L. A new representation for stochastic integrals and equations. J SIAM Control, 1966, 4: 362–371.

[93] Tabata T. Genetics of morphogen gradients. Nat Rev Genet, 2001, 2: 620–630.

[94] Teleman A A, Cohen S M. Dpp gradient formation in the Drosophila wing imagianl disc. Cell, 2000, 103: 971–980.

[95] Tyson J J, Hong C I, Thron C D, et al. A simple model of circadian rhythms based on dimerization and proteolysis of PER and TIM. Biophys J, 1999, 77: 2411–2417.

[96] van Kampen N G. Stochastic Process in Physics and Chemistry. Amsterdam: North-Holland, 1992.

[97] Vilar J M G, Kueh H Y, Barkai N, et al. Mechanisms of noise-resistance in genetic oscillators. Proc Natl Acad Sci USA, 2002, 99: 5988–5992.

[98] Ward A C, van Aesch Y M, Gits J, et al. Novel point mutation in the extracellular domain of the granulocyte colony-stimulating factor (G—CSF) receptor in a case of severe congenital neutropenia hyporesponsive to G—CSF treatment. J Exp Med, 1999, 190: 497–508.

[99] Wolpert L. Positional information revisited. Development, 1989, 107(Suppl): 3–12.

[100] Zordan R E, Galgoczy D J, Johnson A D. Epigenetic properties of white-opaque switching in Candida albicans are based on a self-sustaining transcriptional feedback loop. Proc Natl Acad Sci USA, 2006, 103: 12807–12812.

[101] Zecca M, Basler K, Struhl G. Direct and long-range action of a wingless morphogen gradient. Cell, 1996, 87: 833–844.

[102] 菲利普. 纳尔逊著. 黎明，戴陆如译. 生物物理学：能量，信息，生命. 上海：上海科学技术出版社，2006.

<!-- printed_page: 192; scan_page: 200; pdf_index_0: 199; image: page-200.jpg -->

[103] 葛渭高. 非线性常微分方程边值问题. 北京：科学出版社，2005.

[104] J. D. 沃森，T. A. 贝克，S. P. 贝尔等编著. 杨焕明等译. 基因的分子生物学. 北京：科学出版社，2005.

[105] 雷锦志. 果蝇翅膀器官芽中 Dpp 浓度梯度形成的数学模型. 科学通报，2010，55(11)：984–991.

<!-- printed_page: 193; scan_page: 201; pdf_index_0: 200; image: page-201.jpg -->

## 索引

| 词条 | 英文 | 页码 |
|---|---|---:|
| 阿特金森振子 | Atkinson oscillator | 72 |
| 奥恩斯坦—乌伦贝克过程 | Ornstein-Uhlenbeck process | 24 |
| 白色念珠菌 | Candida albicans, C. albicans | 43 |
| 白噪声 | white noise | 16 |
| 半数最大有效浓度 | half maximal effective concentration, EC50 | 51 |
| 本底水平 | basal level | 44 |
| 本构方程 | constitutive equation | 99 |
| 边值问题 | boundary value problem | 161 |
| 变异系数（变差系数） | coefficient of variance | 33 |
| 操纵子 | operator | 44 |
| 参数估计 | parameter estimation | 125, 133 |
| 常微分方程 | ordinary differential equation, ODE | 158 |
| 尺度分析 | scaling analysis | 45 |
| 大肠杆菌 | Escherichia coli, E. coli | 55 |
| 蛋白质 | protein | 27 |
| 电缆方程 | cable equation | 153 |
| 电压钳 | voltage-clamp | 149 |
| 狄利克雷边界条件 | Dirichlet boundary condition | 100 |
| 动态血液病 | dynamical blood disease | 119 |
| 动作电位 | action potential | 141 |
| 对数正态分布 | log normal distribution | 21 |
| 二阶常微分方程 | second order differential equation | 161 |
| 法拉第常数 | Faraday’s constant | 142 |
| 翻译 | translation | 27 |
| 翻译爆发 | translational bursting | 34 |
| 翻译效率 | translational efficiency | 31 |
| 反应扩散方程 | reaction-diffusion equation | 98, 102 |
| 菲克定律 | Fick law | 99 |
| 费诺因子 | Fano factor | 38 |
| 分岔分析 | bifurcation analysis | 182 |
| 福克尔—普朗克方程 | Fokker-Planck equation | 19, 171 |
| 弗洛凯理论 | Floquet theory | 159 |

<!-- printed_page: 194; scan_page: 202; pdf_index_0: 201; image: page-202.jpg -->

| 词条 | 英文 | 页码 |
|---|---|---:|
| 负反馈 | negative feedback | 71 |
| 负算子 | negative operator | 164 |
| 钙离子通道 | calcium channel | 46 |
| 戈德曼—霍奇金—卡茨方程 | Goldman-Hodgkin-Katz equation | 143 |
| 估计—中值 $\tau$ 跳跃方法 | estimated-midpoint $\tau$ leap method | 19 |
| 合作的 | cooperative | 52 |
| 化学朗之万方程 | chemical Langevin equation | 13, 16 |
| 化学速率方程 | chemical rate equation | 8, 9 |
| 化学主方程 | chemical master equation | 3, 4 |
| 霍奇金—赫胥黎方程 | Hodgkin-Huxley equation | 141, 148, 152 |
| 基础解系 | fundamental system of solutions | 159 |
| 基尔霍夫定律 | Kirchhoff law | 144 |
| 基因 | gene | 28 |
| 基因表达 | gene expression | 1, 27 |
| 基因调控 | gene regulation | 29 |
| 基因调控网络 | gene regulation network | 44 |
| 激活门 | activation gate | 146 |
| 激活子 | activator | 44 |
| 吉莱斯皮算法 | Gillespie algorithm | 6 |
| 钾离子通道 | potassium channel | 149 |
| 脚本语言 | script language | 183 |
| 节律振荡 | rhythm oscillation | 85 |
| 静态涨落 | stationary fluctuation | 31 |
| 凯泽悖论 | Keizer’s paradox | 9 |
| 克雷默斯—穆瓦亚尔展开 | Kramers-Moyal expansion | 174 |
| 扩散系数 | diffusion coefficient | 20, 100 |
| 黎曼积分 | Riemann integral | 169 |
| 离子通道 | ion channel | 141 |
| 粒细胞集落刺激因子 | granulocyte colony-stimulating factor, G—CSF | 123, 132 |
| 零假设 | Null hypothesis | 55 |
| 零斜率线 | Nullcline | 75 |
| 鲁棒性 | robustness | 114 |
| 罗宾边界条件 | Robin boundary condition | 101 |
| 洛姆周期图 | Lomb periodogram | 54 |
| 玛尔萨利亚随机数发生器 | Marsaglia random number generator | 175 |
| 梅茨勒矩阵 | Metzler matrix | 6 |
| 酶催化反应 | enzyme-catalysis reaction | 50 |
| 门控机制 | gating mechanism | 145 |
| 米氏函数 | Michaelis-Menten function | 50 |

<!-- printed_page: 195; scan_page: 203; pdf_index_0: 202; image: page-203.jpg -->

| 词条 | 英文 | 页码 |
|---|---|---:|
| 钠离子通道 | sodium channel | 149 |
| 内部噪声 | intrinsic noise | 13, 68 |
| 内含子 | intron | 28 |
| 能斯特方程 | Nernst equation | 141 |
| 拟平衡假设 | quasi-equilibrium hypothesis | 47, 74 |
| 浓度梯度 | concentration gradient | 115 |
| 诺伊曼边界条件 | Neumann boundary condition | 101 |
| 欧姆定律 | Ohm’s law | 144 |
| 配体 | ligand | 103, 106 |
| 平流 | advection flux | 100 |
| 泊松分布 | Poisson distribution | 13 |
| 启动子 | promotor | 28 |
| 气体常数 | gas constant | 142 |
| 切换 | switch | 60 |
| 趋向性函数 | propensity function | 1 |
| 热力学第二定律 | second law of thermodynamics | 142 |
| 乳糖操纵子 | lac operon | 56 |
| 若尔当标准型 | Jordan canonical form | 5 |
| 上解 | upper solution | 162 |
| 上下解方法 | upper-lower solution method | 161 |
| 生物化学反应 | biochemical reaction | 1 |
| 生物振荡 | biological oscillation | 71 |
| 失活门 | inactivation gate | 146 |
| 时滞微分方程 | delay differential equation | 82 |
| 斯特拉托诺维奇积分 | Stratonovich integral | 23, 37, 170 |
| 斯特林公式 | Stirling formula | 15 |
| 受体 | receptor | 105 |
| 双稳态 | bistability | 58 |
| 守恒率方程 | conservation law equation | 100 |
| 随机激励振子 | stochastic stimuli oscillator | 76 |
| 随机微分方程 | stochastic differential equation | 13, 168 |
| 特征方程 | characteristic equation | 85 |
| 外部噪声 | extrinsic noise | 34 |
| 外显子 | exon | 28 |
| 维纳过程 | Wiener process | 16, 168 |
| 稳定性 | stability | 59 |
| 无量纲分析 | nondimensional analysis | 48 |
| 下解 | lower solution | 162 |
| 希尔函数 | Hill function | 51 |

<!-- printed_page: 196; scan_page: 204; pdf_index_0: 203; image: page-204.jpg -->

| 词条 | 英文 | 页码 |
|---|---|---:|
| 希尔系数 | Hill coefficient | 52 |
| 细胞程序性死亡 | cell programme death | 120 |
| 细胞周期 | cell cycle | 120 |
| 显著性水平 | significance level | 55 |
| 相平面分析 | phase plane analysis | 181 |
| 信使 RNA | message RNA, mRNA | 27 |
| 形态发生素 | morphogen | 98, 103 |
| 形态发生素的浓度梯度 | morphogen gradient | 98 |
| 休眠期 | resting stage | 120 |
| 一维守恒率方程 | one dimensional conservation law equation | 98 |
| 伊藤公式 | Itô formula | 170 |
| 伊藤积分 | Itô integral | 23, 37, 169 |
| 遗传信息 | genetic information | 27 |
| 有色噪声 | color noise | 24, 42 |
| 有限差分 | finite difference | 102 |
| 原假设 | Null hypothesis | 55 |
| 造血系统 | hematopoietic system | 119 |
| 涨落耗散定理 | fluctuation dissipation theorem | 10 |
| 正反馈 | positive feedback | 55 |
| 正态分布 | normal distribution | 16 |
| 周期解 | periodic solution | 74 |
| 周期性白细胞减少症 | cyclical neutropenia, CN | 131 |
| 中心法则 | center dogma | 27 |
| 终止子 | terminator | 28 |
| 转化生长因子 | transforming growth factor, TGF | 104 |
| 转录 | transcription | 1 |
| 转录爆发 | transcriptional bursting | 34 |
| 转录效率 | transcriptional efficiency | 31 |
| 转移矩阵 | transition matrix | 5 |
| 状态改变向量 | state-change vector | 2 |
| 组成型表达 | constitutive expresion | 44 |
| 阻抑物 | repressor | 44 |
| Decapentaplegic, Dpp | — | 104 |
| RNA 聚合酶 | RNA polymerase | 28 |
| XPPAUT | — | 177 |
| $\lambda$ 噬菌体 | $\lambda$ phage | 62 |
| $\tau$ 跳跃算法 | $\tau$ leap algorithm | 8, 18 |
## 提取记录
### 结构化覆盖统计

```yaml
source_file: working/lei_full/00_front_back.md
registry: transcription_issues.json
printed_page_range: "front-matter; 186-196"
scan_page_range: "1-8; 194-204"
pdf_index_0_range: "0-7; 193-203"
printed_page_count: 19
page_marker_count: 19
numbered_formula_count: 0
figure_count: 0
table_count: 0
exercise_count: 0
issue_count: 0
independent_visual_review: NOT_COMPLETED
text_structure_status: VERIFIED
```

- 分配范围：`page-001.jpg`—`page-008.jpg`（内容提要、前言、目录），以及 `page-194.jpg`—`page-204.jpg`（参考文献书页 186—192、索引书页 193—196）。
- 实际覆盖范围：上述两段共 19 张页图，已逐页读取并转录；未处理其他章节。
- 目录：保留全部章、节、子节、附录、参考文献和索引条目及其印刷页码。
- 参考文献：按原书编号 [1]—[105] 逐条转录；第 [14] 条跨书页 186—187，第 [68] 条跨书页 189—190；未调用外部资料补全或校正书目信息，原书拼写形式予以保留。
- 索引：保留书页 193—196 的词条、英文对照及页码；原书无英文对照的条目以“—”占位。
- 公式、图表、习题：本范围内无独立公式、图表或习题内容；目录中的 $\lambda$、$\tau$ 及索引中的同名符号已用 LaTeX 表示。
- 待核清单：无无法辨认位置；无需后续人工核页。
