from timeit import default_timer as timer

class Measure_Runtime:
    def __init__(self, text=None, number_format="%.1f"):
        if text: print(text, end=" ...")        
        self.number_format = number_format

    def __enter__(self):
        self.starttime = timer()
    
    def __exit__(self, et, ev, tb):
        runtime = timer() - self.starttime 
        print(self.number_format % runtime + " s")

