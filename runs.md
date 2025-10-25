Initial training: 

python -m a2.scripts.train_mlp --epochs 10 --max-digits 3 \
  --train-size 20000 --val-size 2000 --test-size 2000 \
  --hidden-dim 256 --num-layers 2

python -m a2.scripts.train_transformer --epochs 10 --max-digits 3 \
  --train-size 20000 --val-size 2000 --test-size 2000

Testing Generalization: 

python -m a2.scripts.train_mlp --epochs 10 --max-digits 2 --test-max-digits 3 \
  --train-size 20000 --val-size 2000 --test-size 2000 \
  --hidden-dim 256 --num-layers 2

python -m a2.scripts.train_mlp --epochs 10 --max-digits 2 --test-max-digits 3 \
  --train-size 20000 --val-size 2000 --test-size 2000 \
  --hidden-dim 256 --num-layers 2
Tuning: 

python -m a2.scripts.train_transformer --nhead 1 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --nhead 2 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --nhead 4 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --nhead 8 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --nhead 16 --epochs 10 -
-max-digits 3

python -m a2.scripts.train_transformer --num-layers 2 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --num-layers 3 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --num-layers 4 --epochs 
10 --max-digits 3

python -m a2.scripts.train_transformer --num-layers 5 --epochs 
10 --max-digits 3

python -m a2.scripts.train_transformer --ffn-dim 128 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --ffn-dim 512 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --ffn-dim 1024 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --train-size 1000 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --train-size 5000 --epochs 10 --max-digits 3

python -m a2.scripts.train_transformer --train-size 50000 --epochs 10 --max-digits 3


Error analysis: 

python -m a2.scripts.train_mlp --epochs 10 --max-digits 3 --hidden-dim 256 --num-layers 2 --train-size 20000 --val-size 2000 --test-size 2000

python -m a2.scripts.train_transformer --epochs 10 --max-digits 3 --num-layers 4

