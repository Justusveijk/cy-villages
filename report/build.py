# Builds the PDF. Needs: pip install typst matplotlib pandas numpy. Usage: python report/build.py
import os, subprocess, sys, typst
here = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, os.path.join(here, 'make_figures.py')], check=True)
typst.compile(os.path.join(here, 'report_v1.typ'), output=os.path.join(here, 'cy-villages-report-v1.pdf'))
