from local_code.base_class.result import result
import pickle

class Result_Saver(result):
    def save(self):
        file_name = f"./result/stage_5_result_{self.dataset_name}.pkl"
        with open(file_name, 'wb') as f:
            pickle.dump(self.data, f)