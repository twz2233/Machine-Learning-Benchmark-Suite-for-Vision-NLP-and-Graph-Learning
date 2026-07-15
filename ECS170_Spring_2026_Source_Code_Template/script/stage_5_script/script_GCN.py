import sys, os
# 关键：确保 Python 能够找到根目录下的 local_code
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Setting_Train_Test_Split import Setting_Train_Test_Split
from local_code.stage_5_code.Evaluate_Accuracy import Evaluate_Accuracy
from local_code.stage_5_code.Result_Saver import Result_Saver

for ds in ['cora', 'citeseer', 'pubmed']:
    print(f"\n--- Running GCN on {ds} ---")
    data_obj = Dataset_Loader()#initialize dataset loader
    data_obj.dataset_name = ds#set dataset name for loading and saving results
    data_obj.dataset_source_folder_path = f"./data/stage_5_data/{ds}"#set dataset source path
    
    #call method, result saver, and evaluator
    method_obj = Method_GCN()
    if ds == 'citeseer':
        method_obj.hidden_dim = 32
        method_obj.dropout = 0.3
        method_obj.max_epoch = 300
        method_obj.random_seed = 2
    result_obj = Result_Saver(); result_obj.dataset_name = ds
    evaluate_obj = Evaluate_Accuracy(); evaluate_obj.dataset_name = ds
    
    setting_obj = Setting_Train_Test_Split()
    setting_obj.prepare(data_obj, method_obj, result_obj, evaluate_obj)
    setting_obj.load_run_save_evaluate()
