from experiment import run_experiments


def depth_variants():
    variants = []

    for depth in [1, 2, 3, 5, 7]:
        # Последний слой создаётся автоматически.
        # Например, depth=3 означает 2 скрытых слоя и 1 выходной.
        widths = [128] * (depth - 1)
        variants.append({"name": f"depth{depth}", "widths": widths})

        if widths:
            variants.extend([
                {"name": f"depth{depth}_dropout", "widths": widths,
                 "dropout": 0.3},
                {"name": f"depth{depth}_bn", "widths": widths,
                 "momentum": 0.1},
                {"name": f"depth{depth}_both", "widths": widths,
                 "dropout": 0.3, "momentum": 0.1},
            ])

    return variants


if __name__ == "__main__":
    run_experiments("depth", depth_variants())