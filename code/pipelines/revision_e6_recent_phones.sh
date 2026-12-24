#!/bin/zsh
# E6: false alarms on recent phone photographs (Wikimedia Commons, 2023-2026 models). Log: runs/e6/run.log
cd "$(dirname "$0")"
P=anchor/bin/python
export DV_WORK=runs/dv2 DV_FEAT=mid PYTORCH_ENABLE_MPS_FALLBACK=1
exec >> runs/e6/run.log 2>&1
while pgrep -f "e6_commons.py select" >/dev/null; do sleep 30; done
echo "== $(date) download (polite, restarted)"; $P -I e6_commons.py download || { echo "download failed"; exit 1; }
echo "== $(date) manifest"; $P -I e6_commons.py manifest || { echo "manifest failed"; exit 1; }
echo "== $(date) ours on e6"
$P anchor_pilot.py --work runs/e6 features --batch 16 --preproc simlbr --skip_train --test_jpeg 95 && \
$P anchor_pilot.py --work runs/e6 score --official genimage && \
$P dejavae.py pairs --set e6 || echo "ours e6 failed"
for d in bfree dda npr alignedforensics spai; do
  echo "== $(date) E1 $d on recent phones"
  $P -I e1_score.py $d --sets e6 > runs/e1/${d}_e6.log 2>&1 || echo "$d e6 failed"
  grep -E "done|FINISHED" runs/e1/${d}_e6.log
done
echo "== $(date) report"; $P e6_report.py > /dev/null 2>&1 || echo "e6 report failed"
echo "== $(date) E6 FINISHED"
