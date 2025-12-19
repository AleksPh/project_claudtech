from Pyro4 import expose
import time
import traceback

class Solver:
    def __init__(self, workers=None, input_file_name=None, output_file_name=None):
        self.input_file_name = input_file_name
        self.output_file_name = output_file_name
        self.workers = workers
        print("Inited Matrix Multiplication Solver")

    def solve(self):
        try:
            if not self.workers or len(self.workers) == 0:
                print("Error: No workers available!")
                return

            print("Workers count: %d" % len(self.workers))

            matrix_sizes = self.read_input()
            if not matrix_sizes:
                print("Error: No matrix sizes to process")
                return

            for size in matrix_sizes:
                print("\n" + "="*70)
                print("Testing matrix size: %dx%d" % (size, size))
                print("="*70)
                
                # Послідовне множення
                seq_time = self.sequential_multiply(size)
                print("Sequential time: %.4f sec" % seq_time)
                
                # Паралельне множення
                par_time = self.parallel_multiply(size)
                print("Parallel time: %.4f sec" % par_time)
                
                speedup = seq_time / par_time if par_time > 0 else 0
                print("Speedup: %.2fx" % speedup)
                
                self.write_output(size, seq_time, par_time, speedup)

        except Exception as e:
            print("CRITICAL EXCEPTION IN SOLVE:")
            print(e)
            traceback.print_exc()

    def sequential_multiply(self, size):
        start = time.time()
      
        result = 0
        for i in range(size):
            for j in range(size):
                for k in range(size):
                    result += (i + k) * (k + j)
        
        end = time.time()
        return end - start

    def parallel_multiply(self, size):
        worker_count = len(self.workers)
        rows_per_worker = size // worker_count
        
        print("Parallel multiplication:")
        print("Rows per worker: %d" % rows_per_worker)
        
        start = time.time()
        mapped = []
        
        for i in range(worker_count):
            start_row = i * rows_per_worker
            if i == worker_count - 1:
                end_row = size - 1
            else:
                end_row = (i + 1) * rows_per_worker - 1
            
            print("Worker %d: rows %d-%d" % (i, start_row, end_row))
            mapped.append(
                self.workers[i].mymap(str(start_row), str(end_row), str(size))
            )
        
        result = self.myreduce(mapped)
        end = time.time()
        
        return end - start

    @staticmethod
    @expose
    def mymap(start_row_str, end_row_str, size_str):
        start_row = int(start_row_str)
        end_row = int(end_row_str)
        size = int(size_str)
        
        result = 0
        for i in range(start_row, end_row + 1):
            for j in range(size):
                for k in range(size):
                    result += (i + k) * (k + j)
        
        return result

    @staticmethod
    @expose
    def myreduce(mapped):
        print("Reduce started")
        total = 0
        
        for res in mapped:
            val = res
            if hasattr(res, 'value'):
                val = res.value
            if val:
                total += val
        
        print("Reduce finished, total: %d" % total)
        return total

    def read_input(self):
        if not self.input_file_name:
            self.input_file_name = "input.txt"
        
        try:
            sizes = []
            with open(self.input_file_name, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        sizes.append(int(line))
            return sizes
        except Exception as e:
            print("Read Input Error: " + str(e))
            return None

    def write_output(self, size, seq_time, par_time, speedup):
        if not self.output_file_name:
            self.output_file_name = "output.txt"
        
        try:
            with open(self.output_file_name, "a") as f:
                f.write("Matrix size: %dx%d, " % (size, size))
                f.write("Sequential: %.4f sec, " % seq_time)
                f.write("Parallel: %.4f sec, " % par_time)
                f.write("Speedup: %.2fx, " % speedup)
                f.write("Workers: %d\n" % len(self.workers))
            print("Output written for %dx%d" % (size, size))
        except Exception as e:
            print("Write Output Error: " + str(e))