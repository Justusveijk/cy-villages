# PLAN — Night 10 (25 Dec 2026): village radius vs accuracy target

Written before any code ran. Bicubic, balanced metrics, same code and base as night 9.

Radius r(k) = distance eps at which the zero-shot penalty reaches 1.5, by log-log interpolation between
neighbouring eps points (mean over shapes). Data: k=1 (new, 2 shapes per eps on the full grid),
k=2 (night 9), k=3 (night 9 plus new eps 0.15 and 0.3 and a second shape at 0.1 and 0.2).
Fit log r = a + p log sigma over k=1,2,3 and compare with the networks' crossing (README sec. 2,
interpolated the same way). Three points: report p as a rough slope, no error bar claimed.
