# infer base class 

from typing import Dict
import json 

from lane_auto_label.core.data_type import BaseFrame

class BaseModelInfer:
    def __init__(self, config: Dict):
        self.config = config

    def infer(self, data: BaseFrame) -> BaseFrame:
        raise NotImplementedError("infer method must be implemented")

    def output(self, data: BaseFrame) -> json:
        raise NotImplementedError("output method must be implemented")



