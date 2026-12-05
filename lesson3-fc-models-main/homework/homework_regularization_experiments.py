from experiment import run_experiments


def regularization_variants():
    widths = [256, 128, 64]
    variants = [{"name": "baseline", "widths": widths}]

    for rate in [0.1, 0.3, 0.5]:
        variants.append({
            "name": f"dropout_{rate}",
            "widths": widths,
            "dropout": rate,
        })

    for momentum in [0.01, 0.1, 0.3]:
        variants.append({
            "name": f"batchnorm_{momentum}",
            "widths": widths,
            "momentum": momentum,
        })

    variants.extend([
        {"name": "dropout_and_bn", "widths": widths,
         "dropout": 0.3, "momentum": 0.1},

        {"name": "l2", "widths": widths,
         "weight_decay": 0.0001},

        {"name": "adaptive_dropout", "widths": widths,
         "dropout": 0.5, "adaptive": True},

        {"name": "adaptive_bn_l2", "widths": widths,
         "dropout": 0.5, "adaptive": True,
         "momentum": 0.1, "weight_decay": 0.0001},
    ])
    return variants


if __name__ == "__main__":
    run_experiments("regularization", regularization_variants())