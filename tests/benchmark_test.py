import time
from pipeforward.benchmark import benchmark_manager


def test_singleton():
    b1 = benchmark_manager.Benchmark()
    b2 = benchmark_manager.Benchmark()
    assert b1 is b2, "Benchmark should be a singleton"


def test_timer_sum():
    bench = benchmark_manager.Benchmark()
    bench.reset_total_time("sum_timer")

    bench.start_timer_sum("sum_timer")
    time.sleep(0.01)
    bench.stop_timer_sum("sum_timer")

    t1 = bench.get_total_time("sum_timer")
    assert t1 > 0

    # add another run
    bench.start_timer_sum("sum_timer")
    time.sleep(0.01)
    bench.stop_timer_sum("sum_timer")

    t2 = bench.get_total_time("sum_timer")
    assert t2 > t1


def test_timer_avg():
    bench = benchmark_manager.Benchmark()
    bench.reset_avg_time("avg_timer")

    for _ in range(3):
        bench.start_timer_avg("avg_timer")
        time.sleep(0.01)
        bench.stop_timer_avg("avg_timer")

    avg = bench.get_avg_time("avg_timer")
    assert 0.009 <= avg <= 0.02, f"Unexpected avg: {avg}"


def test_value_avg():
    bench = benchmark_manager.Benchmark()
    bench._values_avg_total.clear()
    bench._values_avg_count.clear()

    for val in [10, 20, 30]:
        bench.avg_value("score", val)

    avg = bench.get_avg_value("score")
    assert avg == 20, f"Expected avg 20, got {avg}"


def test_save_and_flush(tmp_path):
    bench = benchmark_manager.Benchmark()
    bench._lines.clear()

    bench.save_line("train", "epoch1,0.123")
    bench.save_line("train", "epoch2,0.111")
    bench.save_line("eval", "acc,0.9")

    outfile = tmp_path / "test_output"
    bench.flush(str(outfile))

    # two files should exist: test_output.train.csv and test_output.eval.csv
    train_file = tmp_path / "test_output.train.csv"
    eval_file = tmp_path / "test_output.eval.csv"

    assert train_file.exists()
    assert eval_file.exists()

    train_lines = train_file.read_text().strip().splitlines()
    eval_lines = eval_file.read_text().strip().splitlines()

    assert train_lines == ["epoch1,0.123", "epoch2,0.111"]
    assert eval_lines == ["acc,0.9"]

    # buffers cleared
    assert bench._lines["train"] == []
    assert bench._lines["eval"] == []


def test_access():
    import pipeforward

    assert pipeforward.__name__ == "pipeforward"
