from experiment import run_experiments
import matplotlib.pyplot as plt


def width_variants():
    variants = []
    for size in [64, 256, 1024, 2048]:
        layouts = {
            "narrowing": [size, size // 2, size // 4],
            "constant": [size, size, size],
            "expanding": [size // 4, size // 2, size],
        }
        for shape, widths in layouts.items():
            variants.append({"name": f"{size}_{shape}", "widths": widths})
    return variants


def save_heatmap(folder, summary):
    sizes = [64, 256, 1024, 2048]
    shapes = ["narrowing", "constant", "expanding"]
    scores = {r["model"]: r["best_val_accuracy"] for r in summary}
    grid = [
        [scores.get(f"{size}_{shape}", float("nan")) for shape in shapes]
        for size in sizes
    ]

    fig, ax = plt.subplots(figsize=(7, 4))
    image = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), ["Сужение", "Постоянная", "Расширение"])
    ax.set_yticks(range(4), sizes)
    ax.set_ylabel("Базовая ширина")
    for i, size in enumerate(sizes):
        for j, shape in enumerate(shapes):
            if f"{size}_{shape}" in scores:
                value = grid[i][j]
                ax.text(j, i, f"{value:.1%}", ha="center", va="center",
                        color="white" if value > 0.55 else "black")

    fig.colorbar(image, ax=ax, label="Точность на проверке")
    fig.tight_layout()
    fig.savefig(folder / "heatmap.png")
    plt.close(fig)


if __name__ == "__main__":
    folder, summary = run_experiments("width", width_variants())
    save_heatmap(folder, summary)