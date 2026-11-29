cd ~/.../codebase
ARM=L1-only SEED=42 EPOCHS=50 LINEAR_DECAY_START=36 NUM_WORKERS=16 \
  python train_pix2pix_lpips_ssim_generate_checkpoints_latest.py


  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv -l 5


  chmod +x run_finals.sh
PARALLEL=1 ./run_finals.sh          # sequential, safe
PARALLEL=2 NUM_WORKERS=6 ./run_finals.sh   # two at a time

(base) dll1801@DEGGS111PC16:~/mdpi_manuscript/code/bachelor-thesis/codebase$   nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv -l 5
memory.used [MiB], memory.total [MiB], utilization.gpu [%]
5929 MiB, 24564 MiB, 99 %
5929 MiB, 24564 MiB, 99 %
5929 MiB, 24564 MiB, 99 %
5929 MiB, 24564 MiB, 99 %


nvidia-smi --query-gpu=power.draw,power.limit,clocks.sm,clocks.max.sm --format=csv -l 5

(base) dll1801@DEGGS111PC16:~/mdpi_manuscript/code/bachelor-thesis/codebase$ nvidia-smi --query-gpu=power.draw,power.limit,clocks.sm,clocks.max.sm --format=csv -l 5
power.draw [W], power.limit [W], clocks.current.sm [MHz], clocks.max.sm [MHz]
210.71 W, 230.00 W, 1785 MHz, 2100 MHz
214.03 W, 230.00 W, 1590 MHz, 2100 MHz


(pytorch-img2img) dll1801@DEGGS111PC16:~/mdpi_manuscript/code/bachelor-thesis/codebase$ python split_composition.py 
=== 1. S2 proxy: mean pixel fraction per split ===
split        water   dense_veg  sparse_veg  bare_urban
train         9.5%       25.1%       33.0%       32.4%
val           9.1%       38.8%       32.5%       19.5%
test          7.3%       35.1%       38.0%       19.7%

    scenes by dominant class
split        water   dense_veg  sparse_veg  bare_urban
train      13 ( 7%)     47 (24%)     79 (41%)     53 (28%)
val         3 (10%)     12 (40%)     10 (33%)      5 (17%)
test        1 ( 3%)     10 (33%)     14 (47%)      5 (17%)

=== 2. SEN12MS MODIS IGBP land cover ===
  *_lc tiles or rasterio not available; proxy only
(pytorch-img2img) dll1801@DEGGS111PC16:~/mdpi_manuscript/code/bachelor-thesis/codebase$ 