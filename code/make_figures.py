"""
Figures of the paper as pgfplots (TikZ) drawings in one frame of 180 mm width (tikzfig.py).
PDFs go to figures/, the TikZ sources and their data tables to build/<name>/.

Fig. 1  problem and the two lifts              Fig. 8  liquid inversion against classical
Fig. 2  offline and online steps               Fig. 9  posteriors
Fig. 3  gas properties and the potential       Fig. 10 heterogeneous reservoir
Fig. 4  gas simulator verification             Fig. 11 gas ROM on one parameter set
Fig. 5  bias of classical interpretation       Fig. 12 parametric gas ROM
Fig. 6  snapshot and re-projected OpInf        Fig. 13 gas inversion
Fig. 7  parametric liquid ROM                  Fig. 14 field buildup

    python make_figures.py              all figures
    python make_figures.py fig05 fig10  selected figures
"""
import sys, json
import numpy as np
from paths import RESULTS, FIGURES, BUILD
from tikzfig import PanelFigure as Figure, build_raw
from progress import Progress

OUT = FIGURES; TZ = BUILD
LOGX = r"xmode=log,"
TESTN = {'DD': 'DD', 'DD-BU': 'DD-BU', 'MR-BU': 'MR-BU', 'SD': 'SD'}   # schedules of Sec. 4.1, named in the caption of Fig. 5
GASN = {'conv': 'conventional', 'geo': 'geopressured', 'low': 'low pressure'}


def ticks(lo, hi, step=1):
    return ",".join(f"1e{e}" for e in range(lo, hi + 1, step))


def J(name):
    return json.load(open(RESULTS / name))


# schematics
# Schematic styles of Figs. 1 and 2: rounded dotted text boxes with light fills, square matrices and plots.
SCH_STY = r"""
\tikzset{arr/.style={-{Stealth[length=1.5mm, width=1.1mm]}, line width=0.45pt},
         fr/.style={line width=0.4pt},
         box/.style={line width=0.4pt},
         thin/.style={line width=0.25pt},
         ax/.style={font=\scriptsize, inner sep=0.5pt},
         hdr/.style={font=\footnotesize},
         eq/.style={font=\scriptsize, anchor=west, inner sep=0.5pt},
         lab/.style={font=\scriptsize, align=center},
         crv/.style={line width=0.7pt},
         tbox/.style={line width=0.5pt, rounded corners=2pt, densely dotted}}
"""


FS = r"\footnotesize"


def fig01():
    """Problem schematic. (a) section through the well (one side of the axis) with storage, skin zone and a
    refined radial grid; (b) the three nonlinearities; (c) their terms in the full model; (d) their treatment in
    the reduced model; right bar: the polynomial model with an exact well term. Text in \\footnotesize."""
    P = lambda pts: " ".join(f"({x:.2f},{y:.2f})" for x, y in pts)
    H, TOPS = 18.0, (74.0, 51.0, 28.0)                 # row height and row tops
    COLS = ('cA', 'cG', 'cR')
    XB0, XB1 = 48.0, 66.0                             # (b) plot frames
    XC0, XC1 = 71.2, 114.2                            # (c) boxes
    XD0, XD1 = 121.6, 167.6                           # (d) boxes
    XR0, XR1 = 172.8, 178.8                           # right bar
    AL = 4.2                                          # length of every link arrow
    mid = [t - H / 2 for t in TOPS]
    bot = [t - H for t in TOPS]
    sc = H / 18
    s = np.linspace(0, 1, 60)
    kk = np.c_[XB0 + (XB1 - XB0) * s, bot[0] + sc * (3 + 12 * np.exp(-1.6 * s))]
    zf = 1 - 1.2 * s + 1.3 * s ** 2
    zc = np.c_[XB0 + (XB1 - XB0) * s, bot[1] + sc * (1.5 + 15 * (zf - 0.66) / 0.5)]
    mu = np.c_[XB0 + (XB1 - XB0) * s, bot[1] + sc * (3.0 + 10 * s ** 1.4)]
    sq = (bot[2] + sc * 3.5, bot[2] + sc * 15)
    # (a) section through the well, one side of the axis
    XW0, XW1, XS, XE = 4.5, 8.5, 11.5, 36.0
    YT, YB = 66.0, 34.0
    g, n = 1.33, 8
    cells = [XS + (XE - XS) * (g ** i - 1) / (g ** n - 1) for i in range(1, n)]
    grid = "".join(rf"\draw[thin, cGr] ({x:.2f},{YB}) -- ({x:.2f},{YT});" for x in cells)
    perf = "".join(rf"\draw[line width=0.5pt] ({XW1:.1f},{y:.1f}) -- ({XW1 + 1.6:.1f},{y:.1f});" for y in np.arange(YB + 2.5, YT - 1, 3.5))
    frames = "".join(rf"\draw[tbox, draw={c}, fill={c}!6] ({XC0},{b}) rectangle ({XC1},{t});"
                     rf"\draw[tbox, draw={c}, fill={c}!6] ({XD0},{b}) rectangle ({XD1},{t});"
                     rf"\draw[box] ({XB0},{b}) rectangle ({XB1},{t});" for t, b, c in zip(TOPS, bot, COLS))
    arr = lambda c, x0, y: rf"\draw[arr, {c}] ({x0:.1f},{y:.1f}) -- ({x0 + AL:.1f},{y:.1f})"
    links = "".join(arr(c, XB1 + 0.5, y) + ";" for y, c in zip(mid, COLS))
    links += "".join(arr(c, XC1 + 1.6, y) + rf" node[midway, above, font={FS}, text=cK] {{{w}}};"
                     for y, c, w in zip(mid, COLS, ('lift', 'lift', 'keep')))
    links += "".join(arr(c, XD1 + 0.5, y) + ";" for y, c in zip(mid, COLS))
    links += arr('cA', XE + 3.1, mid[0]) + ";" + arr('cG', XE + 3.1, mid[1]) + ";"
    links += rf"\draw[arr, cR] (6.5,26.6) |- ({XE + 3.1 + AL:.1f},{mid[2]:.1f});"
    # box texts: one equation or phrase per line, line centres measured from the box top
    tc = [("stress-sensitive rock", r"$\Phi(p)=\displaystyle\int_{p_i}^{p}\frac{k(s)}{k_0}\,\frac{\rho(s)}{\mu(s)}\,\mathrm ds$", r"flux $\mathbf T\,\Phi(\mathbf p)$ nonlinear in $p$"),
          ("real gas", r"$\mathbf M\,\mathrm d\mathbf a(\mathbf p)/\mathrm dt$,\ \ $a=\dfrac{\phi(p)}{\phi_i}\dfrac{p}{Z(p)}$", r"accumulation nonlinear in $p$"),
          ("well and wellbore", r"$q_{\mathrm{sf}}=W g(q)\,[\Phi(p_c)-\Phi(p_w)]$", r"$V_w\,\mathrm dv(p_w)/\mathrm dt=q_{\mathrm{sf}}-Q$")]
    td = [(r"$z=e^{-\gamma(p_i-p)}-1$", r"$\dot{\mathbf z}=-\mathbf K\mathbf z-\mathbf z\circ(\mathbf K\mathbf z)$", r"$\hphantom{\dot{\mathbf z}=}-w(1+z_w)\,\mathbf e_w$", "exact, quadratic"),
          (r"$y=a(p)/a_i-1$", r"$\dot{\mathbf y}=-\mathbf K\,\Phi(\mathbf y)-\mathbf e_c\,q_{\mathrm{sf}}/(m_ca_i)$", r"$\Phi(y)\approx c_1y+c_2y^2+c_3y^3$", "linear accumulation"),
          ("kept exact, not learned", r"$S$ and $D$ in $W g(q)$", r"$V_w$ in the wellbore equation")]
    off = {3: (3.4, 9.0, 14.6), 4: (3.0, 6.9, 10.9, 15.0)}
    txt = ""
    for t, lc, ld in zip(TOPS, tc, td):
        txt += "".join(rf"\node[eq] at ({XC0 + 1.2},{t - o:.1f}) {{{l}}};" for o, l in zip(off[len(lc)], lc))
        txt += "".join(rf"\node[eq] at ({XD0 + 1.2},{t - o:.1f}) {{{l}}};" for o, l in zip(off[len(ld)], ld))
    sty = SCH_STY + r"""
\tikzset{ax/.style={font=\footnotesize, inner sep=0.5pt}, eq/.style={font=\footnotesize, anchor=west, inner sep=0.5pt}}
"""
    body = sty + r"""
\node[hdr, anchor=west] at (0.5,79) {(a) well test};
\node[hdr] at (@BC@,79) {(b) nonlinearity};
\node[hdr] at (@CC@,79) {(c) term in the full model};
\node[hdr] at (@DC@,79) {(d) treatment in the reduced model};
% (a) cap rock, layer and base rock
\fill[pattern=north east lines, pattern color=cGr] (@XW1@,@YT@) rectangle (@XE@,70);
\fill[pattern=north east lines, pattern color=cGr] (@XW1@,30) rectangle (@XE@,@YB@);
\fill[cA!6] (@XS@,@YB@) rectangle (@XE@,@YT@);
\fill[pattern=dots, pattern color=cR] (@XW1@,@YB@) rectangle (@XS@,@YT@);
@@GRID@@
\draw[fr] (@XW1@,@YT@) -- (@XE@,@YT@); \draw[fr] (@XW1@,@YB@) -- (@XE@,@YB@);
\draw[fr] (@XW1@,70) -- (@XE@,70); \draw[fr] (@XW1@,30) -- (@XE@,30);
\draw[line width=0.9pt] (@XE@,@YB@) -- (@XE@,@YT@);
% cased wellbore with perforations across the layer
\draw[fr, fill=white] (@XW0@,27) rectangle (@XW1@,72);
\draw[thin] (5,27) -- (5,72); \draw[thin] (8,27) -- (8,72);
@@PERF@@
\node[font=\footnotesize, rotate=90] at (6.5,49.5) {wellbore $V_w$, $p_w$};
\draw[arr] (6.5,72.4) -- (6.5,76.4);
\node[font=\footnotesize, anchor=east] at (6.0,74.6) {$q(t)$};
% annotations
\draw[thin, cR] (10,@YT@) -- (13,74.0);
\node[font=\footnotesize, anchor=west] at (12.6,74.6) {skin zone, $S+D|q|$};
\foreach \yy in {40,50,60} {\draw[-{Stealth[length=1.2mm, width=0.9mm]}, line width=0.35pt, cK!70] (35.4,\yy) -- (12.1,\yy);}
\node[font=\footnotesize, fill=cA!6, inner sep=0.6pt] at (23.5,55) {$p(r,t)$};
\draw[{Stealth[length=1.1mm, width=0.8mm]}-{Stealth[length=1.1mm, width=0.8mm]}, line width=0.3pt] (32.8,@YB@) -- (32.8,@YT@);
\node[font=\footnotesize, fill=cA!6, inner sep=0.6pt] at (32.8,45) {$h$};
\node[font=\footnotesize, rotate=90] at (37.6,50) {no flow};
\node[font=\footnotesize, fill=white, inner sep=0.6pt] at (22.2,68) {cap rock};
\node[font=\footnotesize, fill=white, inner sep=0.6pt] at (22.2,32) {base rock};
\draw[-{Stealth[length=1.2mm, width=0.9mm]}, line width=0.35pt] (@XW1@,25.6) -- (@XE@,25.6);
\node[font=\footnotesize, anchor=north] at (22.2,25.0) {$r$, refined grid};
@@FRAMES@@
% (b) curves
\draw[crv, cA] plot[smooth] coordinates {@@KK@@};
\node[font=\footnotesize, text=cA, anchor=north east] at (@XB1m@,@T0m@) {$e^{-\gamma(p_i-p)}$};
\node[ax, anchor=north] at (@BC@,@B0l@) {$p_i-p$};
\node[ax, rotate=90] at (@XBY@,@M0@) {$k/k_0$};
\draw[crv, cG] plot[smooth] coordinates {@@ZC@@};
\draw[crv, cG, dashed] plot[smooth] coordinates {@@MU@@};
\node[font=\footnotesize, text=cG] at (@XZ@,@YZ@) {$Z$};
\node[font=\footnotesize, text=cG] at (@XMU@,@YMU@) {$\mu$};
\node[ax, anchor=north] at (@BC@,@B1l@) {$p$};
\node[ax, rotate=90] at (@XBY@,@M1@) {$Z,\ \mu$};
\draw[crv, cR] (@XB0@,@SQ0@) -- (@XB1@,@SQ1@);
\fill[cR] (@XB0@,@SQ0@) circle (0.6);
\node[font=\footnotesize, text=cR, anchor=west] at (@XB0p@,@SQ0m@) {$S$};
\node[font=\footnotesize, text=cR, anchor=west] at (@XB0p@,@T2m@) {slope $D$};
\node[ax, anchor=north] at (@BC@,@B2l@) {$|q|$};
\node[ax, rotate=90] at (@XBY@,@M2@) {$S+D|q|$};
@@LINKS@@
@@TXT@@
% the three rows together form the reduced model
\draw[tbox, draw=cK!70, fill=cGr!8] (@XR0@,@B2@) rectangle (@XR1@,@T0@);
\node[font=\footnotesize, rotate=90] at (@RC@,@M1@) {polynomial model with an exact well term};
"""
    rep = {"GRID": grid, "PERF": perf, "FRAMES": frames, "LINKS": links, "TXT": txt, "KK": P(kk), "ZC": P(zc), "MU": P(mu)}
    for k, v in rep.items():
        body = body.replace(f'@@{k}@@', v)
    val = {"XW0": XW0, "XW1": XW1, "XS": XS, "XE": XE, "YT": YT, "YB": YB, "XB0": XB0, "XB1": XB1,
           "XB1m": XB1 - 0.8, "XB0p": XB0 + 1.0, "XBY": XB0 - 2.0, "BC": (XB0 + XB1) / 2, "CC": (XC0 + XC1) / 2,
           "DC": (XD0 + XD1) / 2, "XR0": XR0, "XR1": XR1, "RC": (XR0 + XR1) / 2,
           "T0": TOPS[0], "B2": bot[2], "T0m": TOPS[0] - 0.8, "T2m": TOPS[2] - 3.2,
           "M0": mid[0], "M1": mid[1], "M2": mid[2],
           "B0l": bot[0] - 0.6, "B1l": bot[1] - 0.6, "B2l": bot[2] - 0.6,
           "XZ": XB0 + 2.6, "YZ": TOPS[1] - 3.6, "XMU": XB1 - 2.6, "YMU": TOPS[1] - 3.6,
           "SQ0": sq[0], "SQ1": sq[1], "SQ0m": sq[0] - 2.2}
    for k in sorted(val, key=len, reverse=True):
        body = body.replace(f'@{k}@', f"{val[k]:g}")
    assert '@' not in body.replace('@@', ''), [l for l in body.splitlines() if '@' in l][:3]
    build_raw('fig01', TZ, body, OUT / "fig01.pdf",
              libs="calc,positioning,arrows.meta,decorations.pathreplacing,patterns", height_mm=82)


def fig02():
    """Method schematic. Offline: full model, lifted snapshots, POD basis, query states, re-projection and
    regression, with snapshot OpInf for contrast. Online: parameters, reduced model, BHP and inversion."""
    P = lambda pts: " ".join(f"({x:.2f},{y:.2f})" for x, y in pts)
    rng = np.random.default_rng(4)
    dots = lambda pts, sty, r=0.42: "".join(rf"\fill[{sty}] ({x:.2f},{y:.2f}) circle ({r});" for x, y in pts)
    odots = lambda pts, sty: "".join(rf"\draw[{sty}, line width=0.35pt, fill=white] ({x:.2f},{y:.2f}) circle (0.48);" for x, y in pts)
    W = 18.0                                   # every offline panel is W x W
    C = [12.0, 42.0, 72.0, 102.0]              # left edges of the four columns
    MID = [c + W / 2 for c in C]
    R0, R1 = 94.0, 94.0 + W                    # row 1
    Q0, Q1 = 61.0, 61.0 + W                    # row 2
    cy = (R0 + R1) / 2
    gx = MID[0]
    grid = "".join(rf"\draw[thin, cGr] ({gx + sg * d:.2f},{R0}) -- ({gx + sg * d:.2f},{R1});"
                   rf"\draw[thin, cGr] ({C[0]},{cy + sg * d:.2f}) -- ({C[0] + W},{cy + sg * d:.2f});"
                   for d in (0.0, 0.6, 1.35, 2.45, 4.0, 6.3) for sg in (-1, 1))
    ymat = (rf"\fill[cA!10] ({C[1]},{R0}) rectangle ({C[1] + W},{R1});" +
            "".join(rf"\draw[thin, cGr] ({C[1] + W * j / 14:.2f},{R0}) -- ({C[1] + W * j / 14:.2f},{R1});" for j in range(1, 14)))
    sig = dots([(C[2] + 2.4 + 1.5 * i, R0 + 2.0 + 13.6 * np.exp(-0.45 * i)) for i in range(10)], 'cK')
    s = np.linspace(0.05, 1.0, 11)
    o = np.array([C[3] + 0.6, R0 + 1.0])
    traj = np.c_[o[0] + 16.6 * s, o[1] + 14.6 * np.sin(2.4 * s) * np.exp(-0.4 * s)]
    pert = np.clip(traj + rng.normal(0, 1.1, traj.shape), [C[3] + 0.8, R0 + 0.8], [C[3] + W - 0.8, R1 - 0.8])
    scal = np.clip(np.vstack([o + (traj[j] - o) * a for j in (2, 4, 6) for a in (1.2, 1.35)]), [C[3] + 0.8, R0 + 0.8], [C[3] + W - 0.8, R1 - 0.8])
    tt = np.linspace(0, 1, 120)
    base = Q1 - 2 - 7.6 * (1 - np.exp(-6 * tt))
    tru = np.c_[C[0] + W * tt, base]
    bad = np.c_[C[0] + W * tt, base + 4.6 * tt ** 2.5 * np.sin(24 * tt)]
    # online: three plots of 24 x 12, centred on the model box (y 30)
    tb = np.r_[np.linspace(0, 0.6, 40), np.linspace(0.6, 1, 30)[1:]]
    bhp = np.where(tb <= 0.6, 1 - 0.75 * (1 - np.exp(-12 * tb)), 1 - 0.75 * (1 - np.exp(-7.2)) * np.exp(-14 * (tb - 0.6)))
    bhpc = np.c_[122 + 24 * tb, 24.6 + 10.8 * bhp]
    tf = np.linspace(0.03, 1, 13)
    fit = np.c_[154 + 24 * tf, 30.4 + 8.4 * (1 - np.exp(-5 * tf))]
    obs = fit + np.c_[np.zeros(tf.size), rng.normal(0, 0.6, tf.size)]
    z = rng.normal(size=(140, 2))
    post = np.clip(z @ np.linalg.cholesky([[1.0, 0.85], [0.85, 1.0]]).T * [2.8, 1.5] + [166, 13], [155, 8.6], [177, 17.4])
    tags = "".join(rf"\draw[tbox, draw={c}, fill={c}!6] (8,{yc - 2.4}) rectangle (30,{yc + 2.4}); \node at (19,{yc}) {{{t}}};"
                   rf"\draw[arr, {c}] (30.5,{yc}) -- (37.5,{yc});"
                   for yc, t, c in ((36.5, '$k$', 'cB'), (30, '$S$, $D$, $V_w$', 'cR'), (23.5, r'$\gamma$, gas, $p_i$', 'cA')))
    Da0 = MID[3] - 10.7                        # regression block centred under the query column
    val = {"Da0": Da0, "Da1": Da0 + 4.4, "Db0": Da0 + 5.2, "Db1": Da0 + 11.6, "Dc0": Da0 + 12.4, "Dc1": Da0 + 21.4,
           "Dac": Da0 + 2.2, "Dbc": Da0 + 8.4, "Dcc": Da0 + 16.9, "Xx": Da0 + 23.8,
           "O0": Da0 + 26.2, "O1": Da0 + 32.2, "Oc": Da0 + 29.2, "Ax": Da0 + 34.8,
           "Rr0": Da0 + 37.4, "Rr1": Da0 + 42.4, "Rc": Da0 + 39.9, "Fx": Da0 + 43.6,
           "Oa0": Q1 - 3.8, "Ob0": Q1 - 10.0, "Ob1": Q1 - 4.6, "Oc1": Q0 + 7.2,
           "Oac": Q1 - 1.9, "Obc": Q1 - 7.3, "Occ": Q0 + 3.6, "Dmid": Da0 + 10.7, "QC": (Q0 + Q1) / 2, "QT": Q1 - 3.4, "QD": Q0 + 4.6,
           "Q0l": Q0 - 0.4, "Q0": Q0, "Q1": Q1, "R0": R0, "R1": R1, "CY": cy, "R0l": R0 - 0.4, "R1m": R1 - 3.6,
           "C0": C[0], "C1": C[1], "C2": C[2], "C3": C[3], "E0": C[0] + W, "E1": C[1] + W, "E2": C[2] + W, "E3": C[3] + W,
           "M0": MID[0], "M1": MID[1], "M2": MID[2], "M3": MID[3],
           "A0": C[0] + W + 0.5, "A0e": C[1] - 0.5, "A1": C[1] + W + 0.5, "A1e": C[2] - 0.5,
           "A2": C[2] + W + 0.5, "A2e": C[3] - 0.5, "L0": C[2] - 0.6, "L1": C[3] - 0.6,
           "LG": C[3] + W + 4.0, "LGt": C[3] + W + 5.0, "TOP": R1 + 0.4, "CAP": R0 - 3.6}
    body = SCH_STY + r"""
\tikzset{ax/.style={font=\footnotesize, inner sep=0.5pt}, eq/.style={font=\footnotesize, anchor=west, inner sep=0.5pt},
         lab/.style={font=\footnotesize, align=center, inner sep=0.5pt}}
\draw[cGr, line width=0.4pt, rounded corners=2pt] (0.5,50.5) rectangle (179.5,120.5);
\draw[cGr, line width=0.4pt, rounded corners=2pt] (0.5,0.5) rectangle (179.5,48.5);
\node[rotate=90] at (3.6,85.5) {offline, once per reservoir geometry};
\node[rotate=90] at (3.6,24.5) {online, any test};
% ---- row 1: four equal panels
\draw[fr, fill=white] (@C0@,@R0@) rectangle (@E0@,@R1@);
@@GRID@@
\draw[box] (@C0@,@R0@) rectangle (@E0@,@R1@);
\fill[cR] (@M0@,@CY@) circle (0.8);
@@YMAT@@
\draw[box] (@C1@,@R0@) rectangle (@E1@,@R1@);
\draw[fr] (@C2@,@R0@) rectangle (@E2@,@R1@);
@@SIG@@
\draw[fr] (@C3@,@R0@) rectangle (@E3@,@R1@);
\draw[cB, line width=0.6pt] plot[smooth] coordinates {@@TRAJ@@};
@@PERT@@
@@SCAL@@
@@TRAJD@@
\draw[arr] (@A0@,@CY@) -- (@A0e@,@CY@) node[midway, below] {lift};
\draw[arr] (@A1@,@CY@) -- (@A1e@,@CY@) node[midway, below] {SVD};
\draw[arr] (@A2@,@CY@) -- (@A2e@,@CY@);
\node[ax, anchor=north] at (@M2@,@R0l@) {$i$};
\node[ax, anchor=east] at (@L0@,@R1m@) {$\sigma_i$};
\node[ax, anchor=north] at (@M3@,@R0l@) {$\hat y_1$};
\node[ax, anchor=east] at (@L1@,@R1m@) {$\hat y_2$};
\fill[cB] (@LG@,109) circle (0.48); \node[anchor=west] at (@LGt@,109) {projected $\hat{\mathbf y}_j$};
\draw[cB, line width=0.35pt, fill=white] (@LG@,103) circle (0.48); \node[anchor=west] at (@LGt@,103) {perturbed $\hat{\mathbf y}_j+\bm\epsilon_j$};
\fill[cA] (@LG@,97) circle (0.48); \node[anchor=west] at (@LGt@,97) {scaled $\alpha\hat{\mathbf y}_j$};
\node[lab, anchor=north] at (@M0@,@CAP@) {full-order model\\ at $\theta_1,\dots,\theta_m$};
\node[lab, anchor=north] at (@M1@,@CAP@) {snapshots $\mathbf Y$\\ $y=a(p)/a_i-1$};
\node[lab, anchor=north] at (@M2@,@CAP@) {POD basis $\mathbf V$\\ $\hat{\mathbf y}=\mathbf V^{\mathsf T}\mathbf y$};
\node[lab, anchor=north] at (@M3@,@CAP@) {query states\\ $\hat{\mathbf y}_j$, $\hat{\mathbf y}_j+\bm\epsilon_j$, $\alpha\hat{\mathbf y}_j$};
% re-projection: a smooth arc from the query states back to the full model
\draw[arr, cB] (@M3@,@TOP@) .. controls (@M3@,119.2) and (@M0@,119.2) .. (@M0@,@TOP@);
\node[fill=white, inner sep=1pt, text=cB] at (66,117.2) {evaluate $\mathbf V^{\mathsf T}\mathbf f(\mathbf V\hat{\mathbf y})$ at each query state, no time stepping};
% ---- row 2 left: snapshot inference, reached by a curved dashed arrow from the snapshots
\draw[arr, cR, dashed] (@M1@,82.6) .. controls (@M1@,80.4) and (@M0@,82.0) .. (@M0@,79.4);
\draw[fr] (@C0@,@Q0@) rectangle (@E0@,@Q1@);
\draw[cK, crv] plot[smooth] coordinates {@@TRU@@};
\draw[cR, line width=0.55pt] plot[smooth] coordinates {@@BAD@@};
\node[ax, anchor=north] at (@M0@,@Q0l@) {$t$};
\node[ax, anchor=east] at (11.4,@QC@) {$p_w$};
\node[lab, anchor=west, align=left] at (33,@QC@) {\textcolor{cR}{snapshot OpInf, unstable}\\ $(\hat{\mathbf y}_j-\hat{\mathbf y}_{j-1})/\delta t_j=\mathbf V^{\mathsf T}\mathbf f(\mathbf y_j)$\\ $\neq\mathbf V^{\mathsf T}\mathbf f(\mathbf V\hat{\mathbf y}_j)$, closure term};
% ---- row 2 right: regression, centred under the query column
\draw[arr] (@M3@,82.6) -- (@M3@,79.4);
\draw[box, fill=cB!10] (@Da0@,@Q0@) rectangle (@Da1@,@Q1@); \draw[box, fill=cG!10] (@Db0@,@Q0@) rectangle (@Db1@,@Q1@); \draw[box, fill=cA!10] (@Dc0@,@Q0@) rectangle (@Dc1@,@Q1@);
\node[anchor=base] at (@Dac@,@QT@) {$\hat{\mathbf y}$};
\node[anchor=base] at (@Dbc@,@QT@) {$\hat{\mathbf y}^{\otimes2}$};
\node[anchor=base] at (@Dcc@,@QT@) {$\hat{\mathbf y}^{\otimes3}$};
\node[ax, anchor=north] at (@Dmid@,@Q0l@) {$\mathbf D$};
\node at (@Xx@,@QC@) {$\times$};
\draw[box, fill=cB!10] (@O0@,@Oa0@) rectangle (@O1@,@Q1@); \draw[box, fill=cG!10] (@O0@,@Ob0@) rectangle (@O1@,@Ob1@); \draw[box, fill=cA!10] (@O0@,@Q0@) rectangle (@O1@,@Oc1@);
\node at (@Oc@,@Oac@) {$\mathbf A_1^{\mathsf T}$}; \node at (@Oc@,@Obc@) {$\mathbf H_2^{\mathsf T}$}; \node at (@Oc@,@Occ@) {$\mathbf G_3^{\mathsf T}$};
\node at (@Ax@,@QC@) {$\approx$};
\draw[box, fill=cGr!12] (@Rr0@,@Q0@) rectangle (@Rr1@,@Q1@);
\node at (@Rc@,@QC@) {$\mathbf R$};
\node[anchor=west, inner sep=0.5pt] at (@Fx@,@QC@) {$\begin{array}{@{}l@{}}\min_{\mathbf O}\|\mathbf D\mathbf O^{\mathsf T}-\mathbf R\|_{\mathrm F}^2\\[1pt] \ +\textstyle\sum_i\lambda_i\|\mathbf O_i\|_{\mathrm F}^2\end{array}$};
\node[lab, anchor=east] at (@Da0m@,@QC@) {features\\ scaled by $sc_j$};
\node[ax, anchor=north west] at (@Rr0@,@Q0l@) {targets $\mathbf V^{\mathsf T}\mathbf f(\mathbf V\hat{\mathbf y})-\mathbf r$};
% ---- learned once: a smooth curve into the reduced model
\draw[arr] (@Oc@,60.6) .. controls (@Oc@,52.0) and (96,51.5) .. (96,42.4);
\node[anchor=east] at (113.5,54.4) {learned once};
% ---- online
\node at (19,42.2) {$\theta$};
@@TAGS@@
\draw[tbox, draw=cK!70, fill=cGr!8] (38,18) rectangle (117.6,42);
\node[eq] at (39.4,38.4) {$\dot{\hat{\mathbf y}}=s\big(c_1\mathbf A_1\hat{\mathbf y}+c_2\mathbf H_2\hat{\mathbf y}^{\otimes2}+c_3\mathbf G_3\hat{\mathbf y}^{\otimes3}\big)-\hat{\mathbf b}\,q_{\mathrm{sf}}$};
\node[eq] at (39.4,32.9) {$\dot y_w=(q_{\mathrm{sf}}-Q)/(V_w v_i)$};
\node[eq] at (39.4,27.4) {$q_{\mathrm{sf}}=W g(q)\,[\Phi(y_c)-\Phi_w(y_w)]$};
\node[eq] at (39.4,21.9) {$s=(k/k_{\mathrm{ref}})/a_i$,\ \ $c_j$ and $a_i$ from the gas tables};
\draw[fr] (65.8,5.6) rectangle (89.8,13.6);
\draw[cK, line width=0.6pt] (65.8,6.6) -- (69.6,6.6) -- (69.6,12.4) -- (75.6,12.4) -- (75.6,9.6) -- (81.6,9.6) -- (81.6,6.6) -- (89.8,6.6);
\node[ax, anchor=north] at (77.8,5.2) {$t$};
\node[ax, anchor=east] at (65.2,9.6) {$q$};
\node[anchor=west] at (91.2,9.6) {rate history $q(t)$};
\draw[arr] (77.8,14.0) -- (77.8,17.6);
\draw[arr] (118,30) -- (121.6,30);
\draw[fr] (122,24) rectangle (146,36);
\draw[cB, crv] plot coordinates {@@BHP@@};
\node[ax, anchor=north] at (134,23.6) {$t$};
\node[ax, anchor=south] at (134,36.4) {$\hat p_w(t;\theta)$};
\draw[arr] (146.4,33) .. controls (150.4,33) and (149.6,35) .. (153.6,35);
\draw[arr] (146.4,27) .. controls (151.4,27) and (148.6,16.5) .. (153.6,16.5);
\draw[fr] (154,29) rectangle (178,41);
\draw[cB, crv] plot[smooth] coordinates {@@FIT@@};
@@OBS@@
\node[ax, anchor=north] at (166,28.6) {$t$};
\node[ax, anchor=south east] at (178,41.4) {$\min_\theta\sum_j\big(\hat p_w(t_j;\theta)-p_j^{\mathrm{obs}}\big)^2$};
\draw[fr] (154,7) rectangle (178,19);
@@POST@@
\draw[line width=0.6pt] (164.5,13) -- (167.5,13); \draw[line width=0.6pt] (166,11.5) -- (166,14.5);
\node[ax, anchor=north] at (166,6.6) {$k$};
\node[ax, anchor=east] at (153.4,11) {$\gamma$};
\node[ax, anchor=south] at (166,19.4) {posterior $\pi(\theta\mid p^{\mathrm{obs}})$};
"""
    val["Da0m"] = Da0 - 0.8
    val["Ocp"] = Da0 + 29.2 + 1.2
    for k in sorted(val, key=len, reverse=True):
        body = body.replace(f'@{k}@', f"{val[k]:g}")
    rep = {"GRID": grid, "YMAT": ymat, "SIG": sig, "TRAJ": P(traj), "TRAJD": dots(traj, 'cB'),
           "PERT": odots(pert, 'cB'), "SCAL": dots(scal, 'cA'), "TRU": P(tru), "BAD": P(bad),
           "BHP": P(bhpc), "FIT": P(fit), "OBS": odots(obs, 'cK'), "POST": dots(post, 'cB!75', 0.38), "TAGS": tags}
    for k, v in rep.items():
        body = body.replace(f'@@{k}@@', v)
    assert '@' not in body.replace('@{}', ''), [l for l in body.splitlines() if '@' in l.replace('@{}', '')][:3]
    build_raw('fig02', TZ, body, OUT / "fig02.pdf", height_mm=121)


# gas physics and FOM
def fig03():
    from gaspvt import GasPVT
    f = Figure('fig03', TZ, 4, legend='inside', hsep_mm=17)
    f.h, f.frame_h = 26, 44
    gases = {'conv': (0.65, 200.0, 5000.0), 'geo': (0.70, 282.0, 11600.0), 'low': (0.60, 150.0, 2500.0)}
    sty = {'conv': 'cB', 'geo': 'cR', 'low': 'cG'}
    a, b, c, d = [], [], [], []
    for g, (gg, T, pi) in gases.items():
        pv = GasPVT(gg, T, p_max=15000)
        m = pv.p <= 12000
        fn = f.dat(f"z_{g}", p=pv.p[m][::40], z=pv.z[m][::40], mu=pv.mu[m][::40])
        zi, mui = np.interp(pi, pv.p, pv.z), np.interp(pi, pv.p, pv.mu)
        a.append(rf"\addplot[ln, {sty[g]}] table[x=p, y=z] {{{fn}}}; \addlegendentry{{{GASN[g]}}}")
        a.append(rf"\addplot[only marks, mark=*, mark size=2.1pt, mark options={{fill=black, draw=white, line width=0.7pt}}" + ("" if g == 'low' else ", forget plot") + rf"] coordinates {{({pi},{zi:.4f})}};" + (r" \addlegendentry{$p_i$}" if g == 'low' else ""))
        b.append(rf"\addplot[ln, {sty[g]}, forget plot] table[x=p, y=mu] {{{fn}}};")
        b.append(rf"\addplot[only marks, mark=*, mark size=2.1pt, mark options={{fill=black, draw=white, line width=0.7pt}}, forget plot] coordinates {{({pi},{mui:.5f})}};")
        Phi = pv.potential(pi)
        ai = np.interp(pi, pv.p, pv.v)
        y = pv.v / ai - 1
        sel = (y >= -0.6) & (y <= 0)
        fn = f.dat(f"phi_{g}", y=y[sel][::10], P=Phi[sel][::10] / abs(np.interp(-0.6, y, Phi)))
        c.append(rf"\addplot[ln, {sty[g]}] table[x=y, y=P] {{{fn}}};")
        if g == 'conv':
            ranges = [0.05, 0.1, 0.2, 0.4, 0.6]
            for deg, mk in zip((1, 2, 3), ('o', 'square*', '*')):
                row = []
                for R in ranges:
                    s2 = (y >= -R) & (y <= 0)
                    Zm = np.column_stack([y[s2] ** j for j in range(1, deg + 1)])
                    co = np.linalg.lstsq(Zm, Phi[s2], rcond=None)[0]
                    row.append(np.max(np.abs(Zm @ co - Phi[s2])) / np.max(np.abs(Phi[s2])))
                fn = f.dat(f"err_{deg}", R=ranges, e=row)
                d.append(rf"\addplot[pts, mark={mk}, fill=cB] table[x=R, y=e] {{{fn}}}; \addlegendentry{{degree {deg}}}")
    f.panel(r"xmin=0, xmax=12000, xtick={0,4000,8000,12000}, scaled x ticks=false, xticklabel style={/pgf/number format/1000 sep=}, ymin=0.5, ymax=2, ytick={0.5,1,1.5,2},"
            r"xlabel={$p$ [psia]}, ylabel={$Z$ [-]}, legend pos=north west", a)
    f.panel(r"xmin=0, xmax=12000, xtick={0,4000,8000,12000}, scaled x ticks=false, xticklabel style={/pgf/number format/1000 sep=}, ymin=0, ymax=0.05, ytick={0,0.01,...,0.05},"
            r"scaled y ticks=false, yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}, xlabel={$p$ [psia]}, ylabel={$\mu$ [cP]}, legend pos=south east", b)
    f.panel(r"xmin=-0.6, xmax=0, xtick={-0.6,-0.4,-0.2,0}, ymin=-1, ymax=0, ytick={-1,-0.5,0}, xlabel={$y$ [-]}, ylabel={$\Phi/|\Phi(-0.6)|$ [-]}", c)
    f.panel(LOGX + r"ymode=log, xmin=0.04, xmax=1, xtick={0.04,0.1,0.2,0.4,1}, xticklabels={0.04,0.1,0.2,0.4,1}, ymin=1e-8, ymax=1e0, ytick={" + ticks(-8, 0, 2) + "},"
            r"xlabel={range $|y_{\mathrm{lo}}|$ [-]}, ylabel={fit error [-]}, legend pos=south east", d)
    f.build(OUT / "fig03.pdf")


def fig04():
    z = np.load(RESULTS / "gas_figdata.npz")
    v = J('gas_verify.json')
    f = Figure('fig04', TZ, 3, legend='inside')
    t = z['v_t']
    a, b, c = [], [], []
    for q, col, mk in ((200.0, 'cB', '*'), (3000.0, 'cR', 'triangle*, mark size=2.7pt')):
        fn = f.dat(f"v_{q:g}", t=t, a=z[f'v_ana_{q:g}'] / 1e6, f=z[f'v_fom_{q:g}'] / 1e6)
        a.append(rf"\addplot[ln, {col}] table[x=t, y=a] {{{fn}}}; \addlegendentry{{analytical, {q:g} Mscf/d}}")
        a.append(rf"\addplot[pts, mark={mk}, fill={col}, each nth point=6] table[x=t, y=f] {{{fn}}}; \addlegendentry{{simulator, {q:g} Mscf/d}}")
    from gaspvt import GasPVT
    pv = GasPVT(0.65, 200.0, p_max=15000); Phi = pv.potential(5000.0)
    sk = (np.interp(z['v_pw_3000'], pv.p, Phi) - np.interp(z['v_pw_nd'], pv.p, Phi)) / (1422.0 * 3000.0 * 659.67 / (10.0 * 50.0))
    fn = f.dat("nd", t=t, s=sk)
    b.append(rf"\addplot[pts, fill=cA, each nth point=4] table[x=t, y=s] {{{fn}}};")
    b.append(r"\addplot[ln, cK, dashed, domain=1e-3:1e2] {0.3};")
    b.append(r"\node[font=\footnotesize, anchor=north east] at (rel axis cs:0.97,0.93) {$Dq=0.3$};")
    dm = [8.0, 4.0, 2.0, 1.0]
    e = [v['grid_8'], v['grid_4'], v['small_dd']['max_rel_err'], v['grid_1']]
    fn = f.dat("grid", d=dm, e=np.array(e) * 100)
    c.append(rf"\addplot[pts, fill=cB] table[x=d, y=e] {{{fn}}};")
    f.panel(LOGX + r"ymode=log, xmin=1e-3, xmax=1e2, xtick={" + ticks(-3, 2) + r"}, ymin=1e-2, ymax=1e2, ytick={" + ticks(-2, 2) + r"},"
            r"xlabel={$t$ [hour]}, ylabel={$\Delta\psi$ [$10^6$ psia$^2$/cP]}, legend pos=south east", a)
    f.panel(LOGX + r"xmin=1e-3, xmax=1e2, xtick={" + ticks(-3, 2) + r"}, ymin=0, ymax=0.4, ytick={0,0.1,...,0.4}, xlabel={$t$ [hour]}, ylabel={simulated $Dq$ [-]}", b)
    f.panel(LOGX + r"ymode=log, xmin=0.5, xmax=16, xtick={0.5,1,2,4,8,16}, xticklabels={0.5,1,2,4,8,16}, ymin=0.1, ymax=10, ytick={0.1,1,10}, yticklabels={0.1,1,10},"
            r"xlabel={well-block size $d_{\min}$ [ft]}, ylabel={max error [\%]}", c)
    f.build(OUT / "fig04.pdf")


def fig05():
    """Bias of classical interpretation: liquid (Pedrosa + superposition, KP first order), gas (pseudo-pressure)."""
    liq_cl = J('liquid_classical.json'); kp = J('liquid_first_order.json'); gas_cl = J('gas_classical.json')
    f = Figure('fig05', TZ, 3, legend='inside')
    a, b, c = [], [], []
    for test, col, mk in (('DD', 'cR', 'triangle*, mark size=2.7pt'), ('DD-BU', 'cB', '*'), ('MR-BU', 'cG', 'square*')):
        x = [r for r in liq_cl if r['test'] == test]
        fn = f.dat(f"lc_{test}", x=[r['gdp'] for r in x], k=[100 * (r['k_ped'] / r['k'] - 1) for r in x],
                   g=[100 * (r['g_ped'] / r['gamma'] - 1) for r in x])
        a.append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=x, y=k] {{{fn}}}; \addlegendentry{{{test}}}")
        y = [r for r in kp if r['test'] == test]
        gd = {(r['k'], r['gamma'], r['test']): r['gdp'] for r in liq_cl}
        fn = f.dat(f"kp_{test}", x=[gd[(r['k'], r['gamma'], r['test'])] for r in y], k=[100 * (r['order1']['k'] / r['k'] - 1) for r in y])
        b.append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=x, y=k] {{{fn}}};")
    names = list(gas_cl)
    for j, (tm, col, mk) in enumerate((('real', 'cB', '*'), ('pseudo', 'cA', 'diamond*, mark size=2.7pt'))):
        fn = f.dat(f"gc_{tm}", x=np.arange(1, len(names) + 1) + (j - 0.5) * 0.22, k=[100 * gas_cl[n][tm]['k_err'] for n in names],
                   C=[100 * gas_cl[n][tm]['C_err'] for n in names])
        c.append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=x, y=k] {{{fn}}}; \addlegendentry{{$k$, {'real $t$' if tm == 'real' else 'pseudo-$t$'}}}")
        c.append(rf"\addplot[pts, mark={mk}, fill=white, draw={col}] table[x=x, y=C] {{{fn}}}; \addlegendentry{{$C$, {'real $t$' if tm == 'real' else 'pseudo-$t$'}}}")
    lab = {'MR-ND': r'\strut multi-\\\strut rate', 'BU-big': r'\strut high\\\strut $\Delta p$', 'GP-SS': r'\strut geopres.\\\strut low $\gamma$', 'GP-SS2': r'\strut geopres.\\\strut high $\gamma$'}
    f.panel(r"xmin=0, xmax=1.4, xtick={0,0.2,...,1.4}, ymin=-25, ymax=0, ytick={-25,-20,...,0}, xlabel={$\gamma\,\Delta p_{\max}$ [-]},"
            r"ylabel={$k$ error [\%]}, legend pos=south east", a)
    f.panel(r"xmin=0, xmax=1.4, xtick={0,0.2,...,1.4}, ymin=-8, ymax=0, ytick={-8,-6,...,0}, xlabel={$\gamma\,\Delta p_{\max}$ [-]}, ylabel={$k$ error [\%]}", b)
    f.panel(r"xmin=0.5, xmax=4.5, xtick={1,2,3,4}, xticklabel style={align=center, font=\scriptsize}, xticklabels={" + ",".join("{" + lab[n] + "}" for n in names) + "},"
            r"ymin=-120, ymax=40, ytick={-120,-80,...,40}, ylabel={error [\%]}, legend columns=2, legend pos=south west", c)
    f.build(OUT / "fig05.pdf")


# liquid ROM
def fig06():
    ps = J('liquid_param_study.json'); ab = J('liquid_no_lift.json')
    f = Figure('fig06', TZ, 2, legend='inside')
    rs = sorted(int(r) for r in ps['fixed'])
    a = []
    for key, col, mk, lab in (('plain', 'cR', 'triangle*, mark size=2.7pt', 'snapshot OpInf'), ('reprojected', 'cB', '*', 're-projected OpInf'),
                              ('galerkin', 'cK', 'o', 'POD-Galerkin')):
        vals = [ps['fixed'][str(r)][key] for r in rs]
        vals = [100 * v if np.isfinite(v) else np.nan for v in vals]
        fn = f.dat(f"fixed_{key}", r=rs, e=vals)
        st = "fill=white, draw=cK, mark size=2.9pt" if key == 'galerkin' else f"fill={col}"
        a.append(rf"\addplot[pts, mark={mk}, {st}] table[x=r, y=e] {{{fn}}}; \addlegendentry{{{lab}}}")
    fn = f.dat("param", r=rs, e=[100 * ps['param'][str(r)]['valid'] for r in rs])
    a.append(rf"\addplot[pts, mark=square*, fill=cG] table[x=r, y=e] {{{fn}}}; \addlegendentry{{parametric, held out}}")
    for r in rs:
        if not np.isfinite(ps['fixed'][str(r)]['plain']):
            a.append(rf"\node[text=cR, font=\scriptsize] at (axis cs:{r},3e1) {{$\uparrow$}};")
    b = []
    tests = sorted(ab[0]['tests'])
    for j, (model, col, mk) in enumerate((('linear in p', 'cR', 'triangle*, mark size=2.7pt'), ('quadratic in p', 'cA', 'diamond*, mark size=2.7pt'))):
        xs = [x for x in ab if x['model'] == model]
        for x in xs:
            fn = f.dat(f"ab_{model.replace(' ', '_')}_{x['r']}", r=[x['r']] * len(tests),
                       e=[100 * x['tests'][t] if np.isfinite(x['tests'][t]) else np.nan for t in tests])
            leg = rf" \addlegendentry{{{model[:-1]}$p$}}" if x is xs[0] else ""
            b.append(rf"\addplot[pts, mark={mk}, fill={col}, forget plot={{{'false' if leg else 'true'}}}] table[x=r, y=e] {{{fn}}};{leg}")
    pt = [x for x in ps['tests'] if x['case'].startswith('te_') and '_g1e-03' in x['case']]
    fn = f.dat("ab_lift", r=[14] * len(pt), e=[100 * x['param'] for x in pt])
    b.append(rf"\addplot[pts, mark=*, fill=cB] table[x=r, y=e] {{{fn}}}; \addlegendentry{{lifted quadratic}}")
    f.panel(r"ymode=log, xmin=2, xmax=26, xtick={2,6,10,14,18,22,26}, ymin=1e-5, ymax=1e2, ytick={" + ticks(-5, 2) + r"}, clip=false,"
            r"xlabel={$r$ [-]}, ylabel={validation BHP error [\%]}, legend pos=south west", a)
    f.panel(r"ymode=log, xmin=6, xmax=26, xtick={6,10,14,18,22,26}, ymin=1e-3, ymax=1e3, ytick={" + ticks(-3, 3) + r"},"
            r"xlabel={$r$ [-]}, ylabel={test BHP error [\%]}, legend pos=south east", b)
    f.build(OUT / "fig06.pdf")


def fig07():
    ps = J('liquid_param_study.json')
    f = Figure('fig07', TZ, 2, legend='inside')
    te = ps['tests']
    a = []
    groups = {'DD': ('cR', 'triangle*, mark size=2.7pt'), 'DD-BU': ('cB', '*'), 'MR-BU': ('cG', 'square*')}
    for test, (col, mk) in groups.items():
        typ = lambda c: c.split('_')[1] if c.startswith('te_') else c.split('_')[-1]
        sel = [(j, x) for j, x in enumerate(te) if typ(x['case']) == test]
        fn = f.dat(f"tests_{test}", i=[j + 1 for j, _ in sel], e=[100 * x['param'] for _, x in sel], fx=[100 * x.get('fixed', np.nan) for _, x in sel])
        a.append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=i, y=e] {{{fn}}}; \addlegendentry{{{TESTN[test]}}}")
    a.append(r"\draw[cGr, dashed] (axis cs:18.5,1e-4) -- (axis cs:18.5,1);")
    a.append(r"\node[font=\scriptsize, anchor=north] at (axis cs:9.5,0.9) {design $(S,C)$};")
    a.append(r"\node[font=\scriptsize, anchor=north] at (axis cs:21.5,0.9) {off design};")
    b = []
    rt = {r['case']: r['sec'] for r in J('liquid_rom_timing.json')['runs']}
    sec = [rt.get(x['case'], np.nan) for x in te]
    fn = f.dat("speed", i=np.arange(1, len(te) + 1), s=sec)
    b.append(rf"\addplot[pts, mark=*, mark options={{draw=cB, fill=white, line width=0.6pt}}] table[x=i, y=s] {{{fn}}}; \addlegendentry{{ROM, $r=14$}}")
    ft = {r['case']: r['sec'] for r in J('liquid_fom_timing.json')['runs']}
    fn2 = f.dat("fomtime", i=np.arange(1, len(te) + 1), s=[ft.get(x['case'], np.nan) for x in te])
    b.append(rf"\addplot[only marks, mark=x, mark size=2.6pt, line width=0.7pt, draw=cK] table[x=i, y=s] {{{fn2}}}; \addlegendentry{{FOM}}")
    f.panel(r"ymode=log, xmin=0, xmax=25, xtick={0,5,...,25}, ymin=1e-4, ymax=1e0, ytick={" + ticks(-4, 0) + r"},"
            r"xlabel={test case [-]}, ylabel={BHP error [\%]}, legend pos=south west", a)
    f.panel(r"ymode=log, xmin=0, xmax=25, xtick={0,5,...,25}, ymin=1e-2, ymax=1e3, ytick={" + ticks(-2, 3) + r"},"
            r"xlabel={test case [-]}, ylabel={run time [s]}, legend pos=north west", b)
    f.build(OUT / "fig07.pdf")


def fig08():
    lm = J('liquid_inversion_lm.json')['rows']; liq_cl = J('liquid_classical.json')
    gd = {(r['k'], r['gamma'], r['test']): r for r in liq_cl}
    f = Figure('fig08', TZ, 3, legend='inside')
    pan = [[], [], []]   # (a) ROM k, (b) ROM gamma, (c) classical k (filled) and gamma (crosses), all without noise
    for test, col, mk in (('DD', 'cR', 'triangle*, mark size=2.7pt'), ('DD-BU', 'cB', '*'), ('MR-BU', 'cG', 'square*')):
        for noise, fill in ((0.0, col), (1.0, 'white')):
            x = [r for r in lm if r['test'] == test and r['noise'] == noise]
            gdp = [gd[(r['k'], r['gamma'], r['test'])]['gdp'] for r in x]
            fn = f.dat(f"lm_{test}_{noise:g}", x=gdp, k=[abs(100 * (r['k_hat'] / r['k'] - 1)) + 1e-4 for r in x],
                       g=[abs(100 * (r['g_hat'] / r['gamma'] - 1)) + 1e-4 for r in x])
            leg = rf" \addlegendentry{{{TESTN[test]}}}" if noise == 0 else ""   # filled: no noise, open: 1 psi (caption)
            st = f"fill={fill}" + ("" if noise == 0 else f", draw={col}, forget plot")
            pan[0].append(rf"\addplot[pts, mark={mk}, {st}] table[x=x, y=k] {{{fn}}};{leg}")
            pan[1].append(rf"\addplot[pts, mark={mk}, {st}, forget plot] table[x=x, y=g] {{{fn}}};")
        xr = [r for r in liq_cl if r['test'] == test]
        fn = f.dat(f"cl_{test}", x=[r['gdp'] for r in xr], k=[abs(100 * (r['k_ped'] / r['k'] - 1)) for r in xr],
                   g=[abs(100 * (r['g_ped'] / r['gamma'] - 1)) for r in xr])
        pan[2].append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=x, y=k] {{{fn}}};")
        pan[2].append(rf"\addplot[only marks, mark=x, mark size=2.6pt, line width=0.7pt, draw={col}] table[x=x, y=g] {{{fn}}};")
    pan[2].append(r"\node[font=\scriptsize, anchor=south east, align=left] at (rel axis cs:0.97,0.04) {filled: $k$\\ crosses: $\gamma$};")
    pan[0].append(r"\node[font=\scriptsize, anchor=south east, align=left] at (rel axis cs:0.97,0.04) {filled: no noise\\ open: $1$\,psi noise};")
    base = r"ymode=log, xmin=0, xmax=1.4, xtick={0,0.2,...,1.4}, xlabel={$\gamma\,\Delta p_{\max}$ [-]}, ymin=1e-4, ymax=1e3, ytick={" + ticks(-4, 3) + r"},"
    f.panel(base + r"ylabel={$|k$ error$|$, ROM [\%]}, legend pos=north east", pan[0])
    f.panel(base + r"ylabel={$|\gamma$ error$|$, ROM [\%]}", pan[1])
    f.panel(base + r"ylabel={$|$error$|$, classical [\%]}", pan[2])
    f.build(OUT / "fig08.pdf")


def fig09():
    z = np.load(RESULTS / "liquid_inversion_posteriors.npz")
    f = Figure('fig09', TZ, 3, legend='inside')
    for key, col in (('DD', 'cR'), ('DD_BU', 'cB'), ('MR_BU', 'cG')):
        s = z[key][::12]
        fn = f.dat(f"post_{key}", k=np.exp(s[:, 0]), g=1e4 * np.exp(s[:, 1]))
        f.panel(r"xmin=19, xmax=21, xtick={19,19.5,20,20.5,21}, ymin=4, ymax=6, ytick={4,4.5,5,5.5,6}, xticklabel style={/pgf/number format/fixed},"
                r"xlabel={$k$ [mD]}, ylabel={$\gamma$ [$10^{-4}$ psi$^{-1}$]}",
                [r"\addplot[only marks, mark=+, mark size=4pt, line width=0.5pt, cK] coordinates {(20,5)};",
                 rf"\addplot[only marks, mark=*, mark size=0.6pt, {col}, opacity=0.5] table[x=k, y=g] {{{fn}}};",
                 rf"\node[font=\scriptsize, anchor=south east] at (rel axis cs:0.97,0.03) {{{TESTN[key.replace('_', '-')]}}};"])
    f.build(OUT / "fig09.pdf")


def fig10():
    h = J('liquid_heterogeneous.json')
    import fom
    f = Figure('fig10', TZ, 2, hsep_mm=38, legend='inside')
    e = fom.refined_axis(20000.0, 10000.0, d_min=2.0, growth=1.25, d_max=500.0)
    xc = 0.5 * (e[1:] + e[:-1]) - 10000.0
    fz = np.load(RESULTS / "liquid_heterogeneous_field.npz")['f']
    n = len(xc)
    F = np.log10(fz.reshape(n, n))
    sel = np.where(np.abs(xc) <= 4000)[0]
    X, Y = np.meshgrid(xc[sel], xc[sel])
    with open(f.dir / "field.dat", 'w') as fh:
        fh.write("x y c\n")
        for j in range(len(sel)):
            for i in range(len(sel)):
                fh.write(f"{X[j, i]:.1f} {Y[j, i]:.1f} {F[sel[j], sel[i]]:.4f}\n")
            fh.write("\n")
    a = [r"\addplot[matrix plot*, mesh/cols=" + str(len(sel)) + r", point meta=explicit] table[x=x, y=y, meta=c] {field.dat};",
         r"\addplot[only marks, mark=*, mark size=1.6pt, fill=white, draw=cK] coordinates {(0,0)};"]
    b = []
    tests = h['tests']
    for j, (key, col, mk, lab) in enumerate((('rom_error', 'cB', '*', r'ROM BHP error [\%]'),)):
        fn = f.dat("het_err", i=np.arange(1, len(tests) + 1), e=[100 * x['rom_error'] for x in tests],
                   k0=[abs(100 * (x['fit_noise0']['k'] / float(x['case'].split('_k')[1].split('_')[0]) - 1)) + 1e-4 for x in tests],
                   k1=[abs(100 * (x['fit_noise1']['k'] / float(x['case'].split('_k')[1].split('_')[0]) - 1)) + 1e-4 for x in tests])
        b.append(rf"\addplot[pts, fill=cB] table[x=i, y=e] {{{fn}}}; \addlegendentry{{BHP error, ROM}}")
        b.append(rf"\addplot[pts, mark=square*, fill=cG] table[x=i, y=k0] {{{fn}}}; \addlegendentry{{$|k$ error$|$, no noise}}")
        b.append(rf"\addplot[pts, mark=square*, fill=white, draw=cG] table[x=i, y=k1] {{{fn}}}; \addlegendentry{{$|k$ error$|$, 1 psi}}")
    f.panel(r"view={0}{90}, colormap={bwr}{rgb255=(26,94,158) rgb255=(255,255,255) rgb255=(155,42,26)}, point meta min=-1.2, point meta max=1.2,"
            r"colorbar, colorbar style={width=2.5mm, ytick={-1,0,1}, yticklabels={0.1,1,10}, ylabel={$f$ [-]}, font=\scriptsize},"
            r"xmin=-4000, xmax=4000, ymin=-4000, ymax=4000, xtick={-4000,0,4000}, ytick={-4000,0,4000}, xticklabel style={/pgf/number format/1000 sep=},"
            r"yticklabel style={/pgf/number format/1000 sep=}, xlabel={$x$ [ft]}, ylabel={$y$ [ft]}, axis equal image", a)
    f.panel(r"ymode=log, xmin=0, xmax=14, xtick={0,2,...,14}, ymin=1e-4, ymax=1e2, ytick={" + ticks(-4, 2) + r"}, xlabel={test case [-]},"
            r"ylabel={error [\%]}, legend pos=south west, legend columns=1", b)
    f.build(OUT / "fig10.pdf")


# gas ROM
def fig11():
    one = J('gas_single_case.json'); z = np.load(RESULTS / "gas_single_case_curves.npz")
    f = Figure('fig11', TZ, 3, legend='inside')
    rs = sorted(int(r) for r in one['r'])
    a = []
    sty = {'galerkin': ('cK', 'o', 'POD-Galerkin'), 'reproj3': ('cB', '*', 'OpInf, cubic'),
           'reproj2': ('cG', 'square*', 'OpInf, quadratic'), 'lin_p': ('cR', 'triangle*, mark size=2.7pt', 'linear in $p$')}
    for key, (col, mk, lab) in sty.items():
        e = [max((v[0] if v[0] is not None else np.nan) for v in one['r'][str(r)][key].values()) for r in rs]
        e = [x if np.isfinite(x) and x < 1e3 else np.nan for x in e]
        fn = f.dat(f"one_{key}", r=rs, e=e)
        st = "fill=white, draw=cK, mark size=2.9pt" if key == 'galerkin' else f"fill={col}"
        a.append(rf"\addplot[pts, mark={mk}, {st}] table[x=r, y=e] {{{fn}}}; \addlegendentry{{{lab}}}")
    t = z['t_MR-BU']
    fn = f.dat("bhp", t=t, fom=z['fom_MR-BU'], rom=z['reproj3_MR-BU'], lin=z['lin_p_MR-BU'])
    b = [rf"\addplot[ln, cK] table[x=t, y=fom] {{{fn}}}; \addlegendentry{{FOM}}",
         rf"\addplot[pts, fill=cB, mark size=1.6pt, each nth point=8] table[x=t, y=rom] {{{fn}}}; \addlegendentry{{cubic, $r=10$}}",
         rf"\addplot[ln, cR, dashed] table[x=t, y=lin] {{{fn}}}; \addlegendentry{{linear in $p$}}"]
    sv = np.array(one['sv'])
    fn = f.dat("sv", i=np.arange(1, len(sv) + 1), s=sv)
    c = [rf"\addplot[pts, fill=cB, mark size=1.6pt] table[x=i, y=s] {{{fn}}};"]
    f.panel(r"ymode=log, xmin=2, xmax=16, xtick={2,4,...,16}, ymin=1e-6, ymax=1e2, ytick={" + ticks(-6, 2) + r"}, xlabel={$r$ [-]}, ylabel={max BHP error [\%]}, legend pos=south west", a)
    f.panel(r"xmin=0, xmax=200, xtick={0,50,...,200}, ymin=4300, ymax=5000, ytick={4300,4500,4700,4900}, yticklabel style={/pgf/number format/1000 sep=},"
            r"xlabel={$t$ [hour]}, ylabel={$p_w$ [psia]}, legend pos=south east", b)
    f.panel(r"ymode=log, xmin=0, xmax=20, xtick={0,5,...,20}, ymin=1e-5, ymax=1, ytick={" + ticks(-5, 0) + r"}, xlabel={index [-]}, ylabel={$\sigma_i/\sigma_1$ [-]}", c)
    f.build(OUT / "fig11.pdf")


def fig12():
    gp = J('gas_param.json'); z = np.load(RESULTS / "gas_figdata.npz")
    f = Figure('fig12', TZ, 3, legend='inside')
    rs = sorted(int(r) for r in gp['r'])
    a = []
    for key, col, mk, lab in (('best', 'cB', '*', 'OpInf, cubic'), ('opinf_quad', 'cG', 'square*', 'OpInf, quadratic'), ('galerkin', 'cK', 'o', 'POD-Galerkin')):
        med, mx = [], []
        for r in rs:
            k_ = gp['r'][str(r)]['best'] if key == 'best' else key
            e = [x['err'] for x in gp['r'][str(r)]['test'][k_]]
            med.append(np.median(e)); mx.append(max(e))
        fn = f.dat(f"gp_{key}", r=rs, md=med, mx=mx)
        st = "fill=white, draw=cK, mark size=2.9pt" if key == 'galerkin' else f"fill={col}"
        a.append(rf"\addplot[pts, mark={mk}, {st}] table[x=r, y=md] {{{fn}}}; \addlegendentry{{{lab}}}")
        if key != 'opinf_quad':
            a.append(rf"\addplot[{col}, line width=0.6pt, dashed, mark=none, forget plot] table[x=r, y=mx] {{{fn}}};")
    a.append(r"\node[font=\scriptsize, anchor=north east] at (rel axis cs:0.97,0.97) {dashed: max};")
    b = []
    best = gp['r']['14']['best']
    L = gp['r']['14']['test'][best]
    for g, col, mk in (('conv', 'cB', '*'), ('geo', 'cR', 'square*'), ('low', 'cG', 'triangle*, mark size=2.7pt')):
        sel = [x for x in L if x['gas'] == g]
        fn = f.dat(f"gp_gas_{g}", dp=[x['dp'] for x in sel], e=[x['err'] for x in sel])
        b.append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=dp, y=e] {{{fn}}}; \addlegendentry{{{GASN[g]}}}")
    t = z['test_conv_t']
    fn = f.dat("ex_conv", t=t, fom=z['test_conv_fom'] - 5000.0, rom=z['test_conv_rom'] - 5000.0)
    c = [rf"\addplot[ln, cK] table[x=t, y=fom] {{{fn}}}; \addlegendentry{{FOM}}",
         rf"\addplot[pts, fill=cB, mark size=1.5pt, each nth point=8] table[x=t, y=rom] {{{fn}}}; \addlegendentry{{ROM, $r=14$}}"]
    f.panel(r"ymode=log, xmin=6, xmax=18, xtick={6,8,...,18}, ymin=1e-5, ymax=1e1, ytick={" + ticks(-5, 1) + r"}, xlabel={$r$ [-]},"
            r"ylabel={test BHP error [\%]}, legend pos=south west", a)
    f.panel(r"ymode=log, xmin=0, xmax=700, xtick={0,175,350,525,700}, ymin=1e-4, ymax=1e0, ytick={" + ticks(-4, 0) + r"},"
            r"xlabel={$\Delta p_{\max}$ [psi]}, ylabel={BHP error, $r=14$ [\%]}, legend pos=north west", b)
    f.panel(r"xmin=0, xmax=200, xtick={0,50,...,200}, ymin=-700, ymax=0, ytick={-700,-350,0}, xlabel={$t$ [hour]}, ylabel={$p_w-p_i$ [psi]}, legend pos=south east", c)
    f.build(OUT / "fig12.pdf")


def fig13():
    inv = J('gas_inversion.json'); z = np.load(RESULTS / "gas_figdata.npz")
    f = Figure('fig13', TZ, 3, legend='below', legend_cols=4, legend_from=1, legend_span=(1, 2))
    keys = list(inv['cases'])
    lab = {f"{g}_{s}": i for i, (g, s) in enumerate([(g, s) for g in ('conv', 'geo', 'low') for s in ('DD-BU', 'MR-BU')])}
    a, b = [], []
    for noisy, fill in (('clean', None), ('noisy', 'white')):
        ks = [k for k in keys if k.endswith(noisy)]
        x = [lab[k.rsplit('_', 1)[0]] + 1 + (0.15 if noisy == 'noisy' else -0.15) for k in ks]
        rom = [inv['cases'][k]['rom'] for k in ks]; cl = [inv['cases'][k]['classical'] for k in ks]
        fn = f.dat(f"inv_{noisy}", x=x, kr=[abs(100 * r['rel_k']) + 1e-4 for r in rom], kc=[abs(100 * c['rel_k']) for c in cl],
                   Sr=[abs(r['dS']) + 1e-4 for r in rom], Sc=[abs(c['dS']) for c in cl],
                   Cr=[abs(100 * r['rel_Vw']) + 1e-4 for r in rom], Cc=[abs(100 * c['rel_C']) for c in cl])
        nz = ', 1 psi' if noisy == 'noisy' else ''
        sr = "fill=cB" if noisy == 'clean' else "fill=white, draw=cB"
        sc = "fill=cR" if noisy == 'clean' else "fill=white, draw=cR"
        a.append(rf"\addplot[pts, mark=*, {sr}] table[x=x, y=kr] {{{fn}}};")
        a.append(rf"\addplot[pts, mark=triangle*, mark size=2.7pt, {sc}] table[x=x, y=kc] {{{fn}}};")
        b.append(rf"\addplot[pts, mark=*, {sr}] table[x=x, y=Sr] {{{fn}}}; \addlegendentry{{ROM{nz}}}")
        b.append(rf"\addplot[pts, mark=triangle*, mark size=2.7pt, {sc}] table[x=x, y=Sc] {{{fn}}}; \addlegendentry{{classical{nz}}}")
    xl = r"xmin=0.5, xmax=6.5, xtick={1.5,3.5,5.5}, xticklabels={\strut conventional,\strut geopres.,\strut low $p_i$}, xticklabel style={font=\scriptsize}, extra x ticks={2.5,4.5}, extra x tick labels={}, extra x tick style={major tick length=0pt, grid=major, grid style={cGr, dashed, line width=0.3pt}},"
    t = z['inv_t']
    fn = f.dat("fit", t=t, r=z['inv_rom'] - z['inv_true'], c=z['inv_classical'] - z['inv_true'])
    c = [rf"\addplot[ln, cB] table[x=t, y=r] {{{fn}}}; \addlegendentry{{ROM fit}}",
         rf"\addplot[ln, cR, dashed] table[x=t, y=c] {{{fn}}}; \addlegendentry{{classical fit}}"]
    f.panel(xl + r"ymode=log, ymin=1e-4, ymax=1e2, ytick={" + ticks(-4, 2) + r"}, ylabel={$|k$ error$|$ [\%]}", a)
    f.panel(xl + r"ymode=log, ymin=1e-4, ymax=1e0, ytick={" + ticks(-4, 0) + r"}, ylabel={$|S$ error$|$ [-]}", b)
    f.panel(r"xmin=0, xmax=200, xtick={0,50,...,200}, ymin=-10, ymax=15, ytick={-10,-5,...,15}, xlabel={$t$ [hour]}, ylabel={fit $-$ true BHP [psi]}, legend pos=north east", c)
    f.build(OUT / "fig13.pdf")


def fig14():
    import field_buildup as F
    z = np.load(RESULTS / "gas_figdata.npz"); fl = J('field_buildup.json'); la = J('field_late_fit.json')
    f = Figure('fig14', TZ, 3, legend='inside')
    io = F.IOBS
    dt = F.T_OBS - F.TP
    fn = f.dat("data", t=dt, p=F.P_OBS, full=z['f_full'][io], late=z['f_late'][io], g0=z['f_late_g0'][io])
    ml = dt > 0.014   # the 30 points of the late fit (from 0.016 h)
    fnl = f.dat("data_late", t=dt[ml], p=F.P_OBS[ml], late=z['f_late'][io][ml])
    a = [rf"\addplot[pts, fill=white, draw=cK, mark size=1.7pt] table[x=t, y=p] {{{fn}}}; \addlegendentry{{data}}",
         rf"\addplot[ln, cR, dashed] table[x=t, y=full] {{{fn}}}; \addlegendentry{{whole-record fit}}",
         rf"\addplot[ln, cB] table[x=t, y=late] {{{fn}}}; \addlegendentry{{late fit}}"]
    b = [rf"\addplot[pts, mark=triangle*, fill=cR, mark size=1.7pt] table[x=t, y expr=\thisrow{{full}}-\thisrow{{p}}] {{{fn}}}; \addlegendentry{{whole-record fit}}",
         rf"\addplot[pts, fill=cB, mark size=1.7pt] table[x=t, y expr=\thisrow{{late}}-\thisrow{{p}}] {{{fnl}}}; \addlegendentry{{late fit}}",   # fitted points only
         r"\draw[cGr, dashed] (axis cs:0.014,-15) -- (axis cs:0.014,15);",
         ]
    pf = fl['profile']; pl = la['profile']
    fn1 = f.dat("prof_full", g=[1e4 * x['gamma'] for x in pf], rms=[x['rms'] for x in pf], k=[x['est']['k'] for x in pf])
    fn2 = f.dat("prof_late", g=[1e4 * x['gamma'] for x in pl], rms=[x['rms'] for x in pl], k=[x['est']['k'] for x in pl])
    c = [rf"\addplot[pts, mark=triangle*, mark size=2.7pt, fill=cR] table[x=g, y=k] {{{fn1}}};",
         rf"\addplot[pts, fill=cB] table[x=g, y=k] {{{fn2}}};",
         r"\addplot[ln, cK, dashed, domain=0:15] {78};",
         r"\node[font=\scriptsize, anchor=south west] at (axis cs:0.3,78.4) {published 78 mD};"]
    f.panel(LOGX + r"xmin=1e-3, xmax=1e1, xtick={" + ticks(-3, 1) + r"}, ymin=11350, ymax=11650, ytick={11350,11450,11550,11650}, scaled y ticks=false, yticklabel style={/pgf/number format/1000 sep=},"
            r"xlabel={$\Delta t$ [hour]}, ylabel={$p_{ws}$ [psia]}, legend pos=south east", a)
    f.panel(LOGX + r"xmin=1e-3, xmax=1e1, xtick={" + ticks(-3, 1) + r"}, ymin=-15, ymax=15, ytick={-15,-10,...,15}, xlabel={$\Delta t$ [hour]}, ylabel={model $-$ data [psi]}, legend pos=south east", b)
    f.panel(r"xmin=0, xmax=15, xtick={0,5,10,15}, ymin=70, ymax=95, ytick={70,75,...,95}, xlabel={$\gamma$ [$10^{-4}$ psi$^{-1}$]}, ylabel={fitted $k$ [mD]}", c)
    f.build(OUT / "fig14.pdf")


def ga():
    """Graphical abstract, 180 x 86 mm, in the frame of the figures. Six numbered panels read left to
    right, top row then bottom row: nonlinear well test, polynomial lift, POD basis, re-projected
    queries, parametric operator inference and Bayesian inversion. Columns 44, 66, 44 mm with 13 mm
    gaps, every panel 32 mm high. The curves are schematic."""
    CX = (0.0, 57.0, 136.0)
    CW = (44.0, 66.0, 44.0)
    RY = (47.0, 3.0)
    PH = 32.0
    LA, LC, LF, LD, LS = 0.4, 0.5, 1.1, 0.4, 0.25
    B = [rf"""\tikzset{{ax/.style={{-{{Stealth[length=1.3mm, width=1.0mm]}}, line width={LA}pt}},
    lab/.style={{font=\footnotesize, inner sep=1pt}}, sm/.style={{font=\scriptsize, inner sep=1pt}},
    head/.style={{font=\footnotesize, text=cK!80, inner sep=0pt, anchor=south}}}}"""]


    def pan(c, r):
        x0, y0 = CX[c], RY[r]
        return lambda u, v: (x0 + u, y0 + v)


    def pt(p):
        return f"({p[0]:.2f},{p[1]:.2f})"


    def line(T, pts):
        return " ".join(pt(T(u, v)) for u, v in pts)


    def axes(T, u0, v0, u1, v1, xl, yl):
        return [rf"\draw[ax] {pt(T(u0, v0))} -- {pt(T(u1, v0))};",
                rf"\draw[ax] {pt(T(u0, v0))} -- {pt(T(u0, v1))};",
                rf"\node[lab, anchor=north east] at {pt(T(u1, v0 - 0.4))} {{{xl}}};",
                rf"\node[lab, anchor=north west] at {pt(T(u0 + 0.6, v1))} {{{yl}}};"]


    def head(c, r, text, k):
        return (rf"\node[head] (h{k}) at ({CX[c] + CW[c] / 2:.2f},{RY[r] + PH + 2.0:.2f}) {{{text}}};"
                rf"\node[circle, draw=cK!80, line width={LA}pt, inner sep=0pt, minimum size=3.6mm, font=\scriptsize, text=cK!80, anchor=east] "
                rf"at ([xshift=-1.2mm, yshift=0.75mm]h{k}.south west) {{{k}}};")


    def block(T, u, vt, w, h, col, lev, lab=None, labpos='below'):
        out = [rf"\filldraw[fill={col}!{lev}, draw=cK, line width={LS + 0.1}pt] {pt(T(u, vt))} rectangle ++({w},{-h});"]
        if lab:
            if labpos == 'in':
                out.append(rf"\node[sm] at {pt(T(u + w / 2, vt - h / 2))} {{{lab}}};")
            else:
                out.append(rf"\node[sm, anchor=north] at {pt(T(u + w / 2, vt - h - 0.4))} {{{lab}}};")
        return out


    # 1. nonlinear well test (top left)
    T = pan(0, 0)
    B.append(head(0, 0, "nonlinear well test", 1))
    U0, V0, U1, V1 = 4.0, 13.0, 42.0, 31.0
    B += axes(T, U0, V0, U1, V1, r'$t$', r'$p_w$')
    tt = np.linspace(0, 1, 80)
    tb = 0.55
    p_dd = lambda x: 0.55 * (1 - np.exp(-x / 0.05)) + 0.18 * x
    pw = np.where(tt < tb, 1 - p_dd(tt), 1 - p_dd(tb) + (p_dd(tb) - 0.06) * (1 - np.exp(-(tt - tb) / 0.05)))
    pl = 1 - 0.50 * (1 - np.exp(-tt / 0.05)) - 0.13 * tt
    pl = np.where(tt < tb, pl, pl[np.searchsorted(tt, tb)] + (1 - 0.04 - pl[np.searchsorted(tt, tb)]) * (1 - np.exp(-(tt - tb) / 0.05)))
    fu = lambda x: U0 + 1.5 + (U1 - U0 - 4) * x
    fv = lambda v: V0 + 1.0 + (V1 - V0 - 4) * v
    B.append(rf"\draw[cR, dashed, line width={LD}pt] plot[smooth] coordinates {{{line(T, zip(fu(tt[::2]), fv(pl[::2])))}}};")
    B.append(rf"\draw[cK, line width={LC}pt] plot[smooth] coordinates {{{line(T, zip(fu(tt[::2]), fv(pw[::2])))}}};")
    B.append(rf"\node[sm, anchor=west, text=cR] at {pt(T(fu(0.62), fv(0.30)))} {{linear}};")
    # rate history
    qb, qt = 6.2, 9.6
    B.append(rf"\draw[line width={LS}pt] {pt(T(fu(0), qb))} -- {pt(T(fu(1), qb))};")
    B.append(rf"\draw[cK, line width={LC}pt] {pt(T(fu(0), qb))} -- {pt(T(fu(0), qt))} -- {pt(T(fu(tb), qt))} -- {pt(T(fu(tb), qb))};")
    B.append(rf"\node[sm, anchor=east] at {pt(T(fu(0) - 0.6, (qb + qt) / 2))} {{$q$}};")
    B.append(rf"\node[sm, anchor=north] at {pt(T(22, 4.4))} {{$k(p)=k_0\,e^{{-\gamma(p_i-p)}},\ \ Z(p),\ \mu(p)$}};")

    # 2. polynomial lift (top middle)
    T = pan(1, 0)
    B.append(head(1, 0, "polynomial lift", 2))
    B.append(rf"\node[lab, anchor=west] at {pt(T(0.5, 27.0))} {{$z=e^{{-\gamma(p_i-p)}}-1$}};")
    B.append(rf"\node[lab, anchor=west] at {pt(T(0.5, 20.5))} {{$\dfrac{{\mathrm d\mathbf z}}{{\mathrm dt}}=-\mathbf K\mathbf z-\mathbf z\circ(\mathbf K\mathbf z)$}};")
    B.append(rf"\node[sm, anchor=west, text=cB] at {pt(T(0.5, 14.6))} {{liquid, exactly quadratic}};")
    # gas: Phi(y) plot
    U0, V0, U1, V1 = 39.0, 11.0, 64.0, 31.0
    B += axes(T, U0, V0, U1, V1, r'$y$', r'$\Phi$')
    yy = np.linspace(0, 1, 50)
    ph = 0.15 * yy + 0.35 * yy ** 2 + 0.45 * yy ** 3
    gu = lambda x: U0 + 1.0 + (U1 - U0 - 4) * x
    gv = lambda v: V0 + 1.0 + (V1 - V0 - 5) * v / 0.95
    B.append(rf"\draw[cK, line width={LC}pt] plot[smooth] coordinates {{{line(T, zip(gu(yy), gv(ph)))}}};")
    for x in np.linspace(0.08, 0.96, 8):
        B.append(rf"\fill[cB] {pt(T(gu(x), gv(0.15 * x + 0.35 * x ** 2 + 0.45 * x ** 3)))} circle[radius=0.35mm];")
    B.append(rf"\node[sm, anchor=north west, text=cB] at {pt(T(U0 + 4.5, V1 - 0.3))} {{$c_1y+c_2y^2+c_3y^3$}};")
    B.append(rf"\node[lab, anchor=north] at {pt(T(51.0, 8.4))} {{$y=a(p)/a_i-1$}};")
    B.append(rf"\node[sm, anchor=north, text=cB] at {pt(T(51.0, 3.8))} {{gas, cubic}};")
    B.append(rf"\node[sm, anchor=north] at {pt(T(18.0, 8.4))} {{$q_{{\mathrm{{sf}}}}=W g(q)\big(\Phi(p_c)-\Phi(p_w)\big)$}};")
    B.append(rf"\node[sm, anchor=north] at {pt(T(18.0, 3.8))} {{well term kept exact}};")

    # 3. POD basis (top right)
    T = pan(2, 0)
    B.append(head(2, 0, "POD basis", 3))
    U0, V0, U1, V1 = 4.0, 9.0, 42.0, 31.0
    B += axes(T, U0, V0, U1, V1, r'$i$', r'$\sigma_i$')
    for i in range(16):
        u = U0 + 2.0 + 2.2 * i
        v = V0 + 1.0 + (V1 - V0 - 4) * np.exp(-0.32 * i)
        col = 'cB' if i < 8 else 'cGr'
        B.append(rf"\fill[{col}] {pt(T(u, v))} circle[radius=0.35mm];")
    B.append(rf"\draw[decorate, decoration={{brace, amplitude=0.7mm, mirror}}, cB, line width={LA}pt] {pt(T(U0 + 1.6, V0 - 0.6))} -- {pt(T(U0 + 2.4 + 2.2 * 7, V0 - 0.6))} node[sm, midway, below=0.8mm, text=cB] {{$r$}};")
    B.append(rf"\node[sm, anchor=north] at {pt(T(22, 4.4))} {{$\mathbf V\in\mathbb R^{{n\times r}},\ \ \hat{{\mathbf y}}=\mathbf V^{{\mathsf T}}\mathbf y$}};")

    # 4. re-projected queries (bottom left)
    T = pan(0, 1)
    B.append(head(0, 1, "re-projected queries", 4))
    U0, V0, U1, V1 = 4.0, 13.0, 42.0, 31.0
    B += axes(T, U0, V0, U1, V1, r'$\hat y_1$', r'$\hat y_2$')
    s = np.linspace(0, 1, 40)
    cu = lambda x: U0 + 2.5 + 22 * x
    cv = lambda x: V0 + 2.5 + 13 * np.sin(np.pi * 0.85 * x) * (1 - 0.25 * x)
    B.append(rf"\draw[cGr, line width={LC}pt] plot[smooth] coordinates {{{line(T, zip(cu(s), cv(s)))}}};")
    rng = np.random.default_rng(3)
    for x in np.linspace(0.08, 0.92, 7):
        u, v = cu(x), cv(x)
        B.append(rf"\fill[cB] {pt(T(u, v))} circle[radius=0.4mm];")
        du, dv = rng.normal(0, 1.1, 2)
        B.append(rf"\draw[cB, line width={LS + 0.1}pt] {pt(T(u + du, v + dv))} circle[radius=0.4mm];")
        B.append(rf"\fill[cA] {pt(T(U0 + 2.5 + 0.8 * (u - U0 - 2.5), V0 + 2.5 + 0.8 * (v - V0 - 2.5)))} +(-0.4mm,-0.4mm) rectangle +(0.4mm,0.4mm);")
    lu = 31.0
    B.append(rf"\fill[cB] {pt(T(lu, 28.5))} circle[radius=0.4mm]; \node[sm, anchor=west] at {pt(T(lu + 1.0, 28.5))} {{$\hat{{\mathbf y}}_j$}};")
    B.append(rf"\draw[cB, line width={LS + 0.1}pt] {pt(T(lu, 25.0))} circle[radius=0.4mm]; \node[sm, anchor=west] at {pt(T(lu + 1.0, 25.0))} {{$\hat{{\mathbf y}}_j+\bm\epsilon_j$}};")
    B.append(rf"\fill[cA] {pt(T(lu, 21.5))} +(-0.4mm,-0.4mm) rectangle +(0.4mm,0.4mm); \node[sm, anchor=west] at {pt(T(lu + 1.0, 21.5))} {{$\alpha\hat{{\mathbf y}}_j$}};")
    B.append(rf"\node[sm, anchor=north] at {pt(T(22, 9.6))} {{$\mathbf r_j=\mathbf V^{{\mathsf T}}\mathbf f(\mathbf V\hat{{\mathbf y}}_j)$}};")
    B.append(rf"\node[sm, anchor=north, text=cR] at {pt(T(22, 4.6))} {{$\dfrac{{\hat{{\mathbf y}}_j-\hat{{\mathbf y}}_{{j-1}}}}{{\delta t_j}}\neq\mathbf V^{{\mathsf T}}\mathbf f(\mathbf V\hat{{\mathbf y}}_j)$}};")

    # 5. parametric operator inference (bottom middle)
    T = pan(1, 1)
    B.append(head(1, 1, "parametric operator inference", 5))
    VT, H = 28.0, 13.0
    B += block(T, 1.0, VT, 3.0, H, 'cB', 15, r'$\hat{\mathbf y}$')
    B += block(T, 4.0, VT, 6.0, H, 'cB', 30, r'$\hat{\mathbf y}^{\otimes 2}$')
    B += block(T, 10.0, VT, 9.0, H, 'cB', 45, r'$\hat{\mathbf y}^{\otimes 3}$')
    B.append(rf"\draw[decorate, decoration={{brace, amplitude=0.7mm}}, line width={LA}pt] {pt(T(1.0, VT + 0.5))} -- {pt(T(19.0, VT + 0.5))} node[sm, midway, above=0.7mm] {{$\mathbf D$}};")
    B.append(rf"\node[lab] at {pt(T(21.8, VT - H / 2))} {{$\times$}};")
    B += block(T, 24.5, VT, 5.0, 2.6, 'cA', 25, r'$\mathbf A_1^{\mathsf T}$', 'in')
    B += block(T, 24.5, VT - 2.6, 5.0, 4.4, 'cA', 25, r'$\mathbf H_2^{\mathsf T}$', 'in')
    B += block(T, 24.5, VT - 7.0, 5.0, 7.0, 'cA', 25, r'$\mathbf G_3^{\mathsf T}$', 'in')
    B.append(rf"\node[lab] at {pt(T(32.2, VT - H / 2))} {{$\approx$}};")
    B += block(T, 34.8, VT, 3.0, H, 'cG', 20, r'$\mathbf R$')
    B.append(rf"\node[sm, anchor=west] at {pt(T(40.5, VT - H / 2))} {{$\min_{{\mathbf O}}\|\mathbf D\mathbf O^{{\mathsf T}}-\mathbf R\|_{{\mathrm F}}^2$}};")
    B.append(rf"\node[lab, anchor=north] at {pt(T(33.0, 10.4))} {{$\dfrac{{\mathrm d\hat{{\mathbf y}}}}{{\mathrm dt}}=s\big(c_1\mathbf A_1\hat{{\mathbf y}}+c_2\mathbf H_2\hat{{\mathbf y}}^{{\otimes 2}}+c_3\mathbf G_3\hat{{\mathbf y}}^{{\otimes 3}}\big)-\hat{{\mathbf b}}\,q_{{\mathrm{{sf}}}}$}};")
    B.append(rf"\node[sm, anchor=north] at {pt(T(33.0, 3.2))} {{$s=(k/k_{{\mathrm{{ref}}}})/a_i,\quad c_1,c_2,c_3$ from the gas tables}};")

    # 6. Bayesian inversion (bottom right)
    T = pan(2, 1)
    B.append(head(2, 1, "Bayesian inversion", 6))
    U0, V0, U1, V1 = 4.0, 9.0, 42.0, 31.0
    B += axes(T, U0, V0, U1, V1, r'$k$', r'$\gamma$')
    rng = np.random.default_rng(7)
    C = np.array([[1.0, 0.75], [0.75, 1.0]])
    X = rng.multivariate_normal([0, 0], C, 260)
    cu, cv = 23.0, 20.0
    for a, b in X:
        B.append(rf"\fill[cB!55] {pt(T(cu + 4.2 * a, cv + 3.6 * b))} circle[radius=0.22mm];")
    w, Vv = np.linalg.eigh(C)
    ang = np.degrees(np.arctan2(Vv[1, 1] * 3.6, Vv[0, 1] * 4.2))
    B.append(rf"\draw[cK, line width={LC}pt, rotate around={{{ang:.1f}:{pt(T(cu, cv))}}}] {pt(T(cu, cv))} ellipse ({2 * 4.2 * np.sqrt(w[1]) * 0.95:.2f}mm and {2 * 3.6 * np.sqrt(w[0]) * 1.05:.2f}mm);")
    B.append(rf"\draw[cR, line width={LF}pt] {pt(T(cu - 1.2, cv))} -- {pt(T(cu + 1.2, cv))} {pt(T(cu, cv - 1.2))} -- {pt(T(cu, cv + 1.2))};")
    B.append(rf"\node[sm, anchor=north west] at {pt(T(U0 + 5.0, V1 - 0.2))} {{$\pi(\theta\mid p_w^{{\mathrm{{obs}}}})$}};")
    B.append(rf"\node[sm, anchor=north] at {pt(T(22, 4.4))} {{$\theta=(k,S,Dq,V_w,\gamma)$}};")

    build_raw('graphical_abstract', TZ, "\n".join(B), OUT / "graphical_abstract.pdf", height_mm=86)


if __name__ == "__main__":
    sel = sys.argv[1:] or [f'fig{i:02d}' for i in range(1, 15)] + ['ga']
    OUT.mkdir(exist_ok=True)
    bar = Progress('figures', len(sel))
    for s in sel:
        globals()[s](); bar.step(note=s); print(s, 'ok', flush=True)
