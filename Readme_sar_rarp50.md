
## Create Configuration File
python utils/gen_config.py --dataset_path /path/to/dataset --dataset_name new_dataset --output_config new_dataset.yaml --base_config configs/breakfast.yaml


python utils/gen_config.py --dataset_path ./data/sar_rarp50/visual_features_reproduce_summer --dataset_name sar_rarp50_reproduce_summer --output_config sar_rarp50_reproduce_summer.yaml --base_config configs/breakfast.yaml





# experiment result
split1
Iter1000, loss:2.9, 
          AccB:93.389, Acc:93.389, F1@0.10:96.164, F1@0.25:95.854, F1@0.50:93.374, 
Iter2000, loss:2.2, 
          AccB:96.293, Acc:96.293, F1@0.10:98.577, F1@0.25:98.269, F1@0.50:97.731, 
TESTING~~~~~~~~~~
Edit:86.1, AccB:88.9, Acc:88.9, F1@0.10:90.8, F1@0.25:90.2, F1@0.50:84.8, 

------------------------------------Update Learning rate--------------------------------
Iter3000, loss:1.6, 
          AccB:98.217, Acc:98.217, F1@0.10:99.771, F1@0.25:99.695, F1@0.50:99.542, 
Iter4000, loss:1.5, 
          AccB:98.620, Acc:98.620, F1@0.10:99.961, F1@0.25:99.961, F1@0.50:99.885, 
TESTING~~~~~~~~~~
Edit:83.9, AccB:86.5, Acc:86.5, F1@0.10:89.9, F1@0.25:88.4, F1@0.50:82.5, 

Iter5000, loss:1.4, 
          AccB:98.783, Acc:98.783, F1@0.10:99.847, F1@0.25:99.847, F1@0.50:99.771, 
Best Checkpoint: 2000


split2:
Iter1000, loss:3.1, 
          AccB:93.852, Acc:93.852, F1@0.10:96.829, F1@0.25:96.613, F1@0.50:94.956, 
Iter2000, loss:2.1, 
          AccB:96.339, Acc:96.339, F1@0.10:98.464, F1@0.25:98.393, F1@0.50:97.536, 
TESTING~~~~~~~~~~
Edit:85.5, AccB:87.9, Acc:87.9, F1@0.10:91.5, F1@0.25:91.2, F1@0.50:84.3, 

------------------------------------Update Learning rate--------------------------------
Iter3000, loss:1.5, 
          AccB:98.335, Acc:98.335, F1@0.10:99.575, F1@0.25:99.575, F1@0.50:99.150, 
Iter4000, loss:1.4, 
          AccB:98.653, Acc:98.653, F1@0.10:99.787, F1@0.25:99.787, F1@0.50:99.505, 
TESTING~~~~~~~~~~
Edit:86.5, AccB:88.2, Acc:88.2, F1@0.10:92.7, F1@0.25:92.1, F1@0.50:84.5, 

Iter5000, loss:1.4, 
          AccB:98.655, Acc:98.655, F1@0.10:99.610, F1@0.25:99.610, F1@0.50:99.469, 
Best Checkpoint: 4000

split3:
Iter1000, loss:3.1, 
          AccB:93.512, Acc:93.512, F1@0.10:96.398, F1@0.25:96.260, F1@0.50:94.390, 
Iter2000, loss:2.6, 
          AccB:95.394, Acc:95.394, F1@0.10:98.190, F1@0.25:97.985, F1@0.50:95.459, 
TESTING~~~~~~~~~~
Edit:91.6, AccB:90.8, Acc:90.8, F1@0.10:94.5, F1@0.25:94.2, F1@0.50:90.5, 

------------------------------------Update Learning rate--------------------------------
Iter3000, loss:1.8, 
          AccB:97.979, Acc:97.979, F1@0.10:99.489, F1@0.25:99.489, F1@0.50:99.285, 
Iter4000, loss:1.5, 
          AccB:98.409, Acc:98.409, F1@0.10:99.626, F1@0.25:99.626, F1@0.50:99.354, 
TESTING~~~~~~~~~~
Edit:88.2, AccB:90.6, Acc:90.6, F1@0.10:93.3, F1@0.25:92.6, F1@0.50:89.2, 

Iter5000, loss:1.4, 
          AccB:98.732, Acc:98.732, F1@0.10:99.830, F1@0.25:99.830, F1@0.50:99.762, 
Best Checkpoint: 2000

split4:
Iter1000, loss:3.0, 
          AccB:93.530, Acc:93.530, F1@0.10:96.620, F1@0.25:96.278, F1@0.50:93.956, 
Iter2000, loss:2.3, 
          AccB:96.259, Acc:96.259, F1@0.10:98.466, F1@0.25:98.398, F1@0.50:97.580, 
TESTING~~~~~~~~~~
Edit:87.8, AccB:89.1, Acc:89.1, F1@0.10:92.6, F1@0.25:92.3, F1@0.50:87.3, 

------------------------------------Update Learning rate--------------------------------
Iter3000, loss:1.7, 
          AccB:98.029, Acc:98.029, F1@0.10:99.595, F1@0.25:99.527, F1@0.50:99.190, 
Iter4000, loss:1.5, 
          AccB:98.367, Acc:98.367, F1@0.10:99.561, F1@0.25:99.494, F1@0.50:99.359, 
TESTING~~~~~~~~~~
Edit:86.9, AccB:88.4, Acc:88.4, F1@0.10:92.1, F1@0.25:91.7, F1@0.50:87.8, 

Iter5000, loss:1.4, 
          AccB:98.530, Acc:98.530, F1@0.10:99.797, F1@0.25:99.797, F1@0.50:99.393, 
Best Checkpoint: 4000

split5:
Iter1000, loss:3.0,
          AccB:93.444, Acc:93.444, F1@0.10:96.744, F1@0.25:96.529, F1@0.50:94.597,
Iter2000, loss:2.1,
          AccB:96.570, Acc:96.570, F1@0.10:98.538, F1@0.25:98.467, F1@0.50:97.540,
TESTING~~~~~~~~~~
Edit:91.6, AccB:88.3, Acc:88.3, F1@0.10:94.2, F1@0.25:92.5, F1@0.50:87.4,

------------------------------------Update Learning rate--------------------------------
Iter3000, loss:1.6,
          AccB:98.271, Acc:98.271, F1@0.10:99.397, F1@0.25:99.397, F1@0.50:99.256,
Iter4000, loss:1.5,
          AccB:98.623, Acc:98.623, F1@0.10:99.682, F1@0.25:99.540, F1@0.50:99.470,
TESTING~~~~~~~~~~
Edit:84.2, AccB:86.3, Acc:86.3, F1@0.10:90.8, F1@0.25:89.3, F1@0.50:81.8,

Iter5000, loss:1.4,
          AccB:98.703, Acc:98.703, F1@0.10:99.646, F1@0.25:99.646, F1@0.50:99.646,
Best Checkpoint: 2000


# hard-voting
5个模型分别在 test.split0.bundle 上测试并保存预测
# test using the trained model obtained from split_1
python run_split0_inference.py \
  --cfg configs/sar_rarp50_reproduce_summer.yaml \
  --log_root ./log/sar_rarp50_reproduce_summer \
  --splits split1 \
  --eval_split split0 \
  --output_subdir test_split0_preds

# test using the trained model obtained from split_2
python run_split0_inference.py \
  --cfg configs/sar_rarp50_reproduce_summer.yaml \
  --log_root ./log/sar_rarp50_reproduce_summer \
  --splits split2 \
  --eval_split split0 \
  --output_subdir test_split0_preds

# Hard voting 融合5个模型预测
  python ensemble_hard_vote.py \
  --file_list ./data/sar_rarp50/visual_features_reproduce_summer/splits/test.split0.bundle \
  --prediction_dirs \
    ./log/sar_rarp50_reproduce_summer/split1/test_split0_preds \
    ./log/sar_rarp50_reproduce_summer/split2/test_split0_preds \
    ./log/sar_rarp50_reproduce_summer/split3/test_split0_preds \
    ./log/sar_rarp50_reproduce_summer/split4/test_split0_preds \
    ./log/sar_rarp50_reproduce_summer/split5/test_split0_preds \
  --output_dir ./log/sar_rarp50_reproduce_summer/ensemble_split0_txt \
  --output_txt

  # 基于融合结果计算 metric
