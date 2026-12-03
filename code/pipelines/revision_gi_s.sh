#!/bin/zsh
# Symmetric GenImage control (TIFS revision): both classes resized to 224 x 224. Ours, then the five released detectors.
cd "$(dirname "$0")/.."
P=anchor/bin/python
export DV_WORK=runs/dv2 DV_FEAT=mid PYTORCH_ENABLE_MPS_FALLBACK=1
echo "== $(date) ours on gi_s"
$P anchor_pilot.py --work runs/gi_s features --batch 16 --preproc simlbr --skip_train --test_jpeg 95 && \
$P anchor_pilot.py --work runs/gi_s score --official genimage && \
$P dejavae.py pairs --set gi_s || echo "ours gi_s failed"
for d in npr dda bfree spai alignedforensics; do
  echo "== $(date) E1 $d on gi_s"
  $P -I e1_score.py $d --sets gi_s > runs/e1/${d}_gis.log 2>&1 || echo "E1 $d gi_s failed"
  grep -E "done|FINISHED" runs/e1/${d}_gis.log
done
echo "== $(date) GIS FINISHED"
