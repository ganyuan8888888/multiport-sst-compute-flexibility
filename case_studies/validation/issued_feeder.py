"""Run the weak-supply optimizer for each issued policy, with one common physical loss meter."""
from threadpoolctl import threadpool_limits
from voltage_limit_study import run as storage
from voltage_task_recourse import run as tasks

if __name__=="__main__":
    with threadpool_limits(1):
        storage(issued=True)
        tasks(issued=True)
