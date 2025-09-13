from . import continualworld
from time import time
import os

class FetchPath():
    def __init__(self,*args,**kwargs):
        self.args = args
        self.kwargs = kwargs
        self.resume =args.resume
        self.pretrained_direc = args.pretrained_direc
        self.task_name = args.task_name
        pass

    def fetch_model_path(self, pretrained_direc, env_name, item_idx=0):
        env_direc = os.path.join(pretrained_direc, env_name)
        selected_item = sorted([item for item in os.listdir(env_direc)])[item_idx]
        output_direc = os.path.join(env_direc, selected_item)
        return output_direc

    def get_path(self):

        if self.resume:
            pass

        self.start_time = time()
        # todo: all single tasks can be integrate into one task
        single_actor_path = self.fetch_model_path(self.pretrained_direc, task_name, 0)
        pass
