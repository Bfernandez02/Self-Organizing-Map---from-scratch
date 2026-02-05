from pathlib import Path
from SOM import SOM
from utilities import *


def run_som_training(data_file, dimensions, grid_sizes=(5, 6, 7), output_folder="som_output"):
    """Run SOM training on the specified dataset for various grid sizes.
    Args:
        data_file: Path to the dataset file
        dimensions: Number of features in the dataset
        grid_sizes: Tuple of grid sizes to train SOMs on
        output_folder: Folder to save output CSVs and heatmaps
    """
    # Make folder for results
    output_path = Path(output_folder)
    output_path.mkdir(exist_ok=True)

    # load and process data
    X_train, _, y_train, _ = process_dataset(data_file, test_size=None, normalize=True)

    # train SOM for each grid size
    for grid_size in grid_sizes:
        print(f"\nTraining {grid_size}x{grid_size} SOM on {data_file}...")

        # create and train the map
        som = SOM(grid_size, grid_size, dimensions, T=2000, alpha=1.0)
        heatmap = som.train(X_train, y_train)

        # generate file names
        file_name = Path(data_file).stem
        csv_file = output_path / f"{file_name}_{grid_size}x{grid_size}.csv"
        image_file = output_path / f"heatmap_{file_name}_{grid_size}x{grid_size}.png"

        # save results
        export_csv(heatmap, csv_file)
        export_heatmap(heatmap, image_file, title=f"{data_file}  {grid_size}x{grid_size}")
        print(f"Saved CSV to {csv_file} and heatmap to {image_file}.")


if __name__ == "__main__":
    # run training on both datasets
    run_som_training("L30fft16.out", dimensions=16)
    run_som_training("L30fft_32.out", dimensions=32)

    print("\nFinished training all SOMs.")
