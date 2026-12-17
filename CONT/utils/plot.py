import os
import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

IDX = pd.IndexSlice


sns.set(style="whitegrid", context="notebook", rc={"figure.figsize": (8, 5)})

def plot_loss(df_results):
    """
    Plot training and validation loss from a DataFrame containing training results.

    Args:
        df_results (pandas.DataFrame): DataFrame containing training results with columns 'epoch', 'train', and 'val'.

    Returns:
        None
    """
    # Plot training and validation loss using Seaborn
    sns.lineplot(df_results, x="epoch", y="train", marker="o", label="train")
    sns.lineplot(df_results, x="epoch", y="val", marker="o", label="val")

    # Set plot title and axis labels
    plt.title("Training and Validation Error")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    # Set y-axis lower limit to 0
    plt.ylim(0, None)

    plt.show(block=False)

    return


def plot_prediction(model, data_loader, device, idx=None, loader=''):
    """
    Plot predicted moments and compare with ground truth, given an index of a data loader.

    Args:
        model (torch.nn.Module): The trained model for predicting moments.
        data_loader (torch.utils.data.DataLoader): Data loader containing the dataset.
        device (torch.device): Device on which to run the model (e.g., CPU or GPU).
        idx (int, optional): Index of the data loader to visualize. If None, a random index is chosen. Default is None.
        loader (str, optional): Identifier for the loader being used ('train', 'val', or 'test'). Default is an empty string.

    Returns:
        None
    """
    # predict
    model.eval()
    # If no index is provided, randomly choose one
    if idx is None:
        idx = np.random.randint(0, len(data_loader))

    # Extract sample data from the dataset
    sample = data_loader.dataset[idx]
    pi_data = sample["pi"]
    reference = sample['moments']
    imu = sample["imu"]
    aux = sample["level"]

    # Extract file name for display
    file = sample["file"].split(os.sep)[-1]

    # Perform prediction using the model
    pred = model(
        pi_data.reshape(1, pi_data.shape[0], -1).to(device),
        aux.reshape(1, aux.shape[0], -1).to(device),
        imu.reshape(1, imu.shape[0], -1).to(device)
    ).cpu().detach().numpy()

    # Prepare DataFrames for predicted and true moments
    df_pred = pd.DataFrame(pred.squeeze()[[2, 0, 1], :],
                           index=['sagittal (pred)', 'frontal (pred)', 'transverse (pred)']).T
    df_true = pd.DataFrame(reference.cpu().detach().numpy()[[2, 0, 1], :], index=['sagittal', 'frontal', 'transverse']).T

    # Convert index to seconds for easier interpretation
    df_pred.index = df_pred.index / 100
    df_true.index = df_true.index / 100

    # Plotting
    fig, ax = plt.subplots(3, figsize=[12, 8], sharex='all')
    fig.suptitle(f"Reference vs. Pred Knee Moments for '{'_'.join(file.split('_')[:5])}' ({loader.upper()})",
                 fontsize=18)
    for i, (color_pred, color_true) in enumerate(zip(['b', 'orange', 'g'], ['darkblue', 'darkorange', 'darkgreen'])):
        # Plot predicted and true moments for each direction
        df_pred.iloc[:, i].plot(ax=ax[i], color=color_pred, linewidth=4, alpha=.9)
        df_true.iloc[:, i].plot(ax=ax[i], color=color_true, linewidth=2.5)
        ax[i].set_title(df_true.columns[i])
        ax[i].set_xlim([1, 5])  # Limit x-axis to 1-5 seconds
        ax[i].set_xlabel('Time [s]')
        ax[i].legend(["predicted", "reference"], frameon=False, loc="upper right")
        ax[i].set_ylabel("[Nm/kg]")

    plt.tight_layout()
    plt.show(block=False)


def plot_single_frame_image(
        frame_data,
        ax,
        output_path,
        title,
        cmap="viridis",
        xlabel="Sensor Column",
        ylabel="Sensor Row",
        colorbar_label="Pressure Value",
        show_plot=False,
        cop_data=None,
        naked=False,
        show_zones=False,
        is_lambda=False,
        flip=False,
        vmax=1,

):
    """
    Plot and save a single pressure frame as an image with colorbar

    :param frame_data: 2D array of pressure values to visualize
    :type frame_data: np.ndarray
    :param output_path: Full path where to save the image (nowhere if None)
    :type output_path: str
    :param title: Title for the plot
    :type title: str
    :param cmap: Colormap to use for the visualization
    :type cmap: str
    :param xlabel: Label for x-axis
    :type xlabel: str
    :param ylabel: Label for y-axis
    :type ylabel: str
    :param colorbar_label: Label for the colorbar
    :type colorbar_label: str
    :param show_plot: Whether to display the plot interactively
    :type show_plot: bool
    :param cop_data: Center of Pressure data as Nx2 array where each row is (row, column), or a single (row, column) tuple (optional)
    :type cop_data: np.ndarray | tuple[float, float] | None
    :param naked: If True, plot without axes and labels
    :type naked: bool
    :param show_zones: If True, overlay zone boundaries on the plot
    :type show_zones: bool
    :param is_lambda: If True, adjust plot settings for lambda environment -> return instead of saving files
    :type is_lambda: bool
    :param flip: If True, flip the x-axis to match typical foot orientation
    :type flip: bool
    """

    # vmax = 0.1
    zones = {
    "total_foot": [(0, 31), (0, 11)],  # (0 - 100 %)
    "toes": [(0, 6), (0,6)],  # (0 - 16 %)
    "forefoot": [(6, 11), (0,6)],  # (16 - 45 %)
    "midfoot": [(11, 21), (0,11)],  # (45 - 71 %)
    "rearfoot": [(21, 31), (0, 11)] # (71 - 100 %)
}
    # fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    try:
        im = ax.imshow(np.nan_to_num(frame_data), cmap=cmap, aspect="equal", interpolation="gaussian",
                       vmin=0, vmax=vmax)
        ax.set_title(title)
        if naked:
            ax.axis('off')
        else:
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(colorbar_label, rotation=270, labelpad=20)

        # Draw COP trajectory if provided
        if cop_data is not None:
            # Handle both single tuple and array of tuples
            if isinstance(cop_data, tuple):
                # Single COP point (backward compatibility)
                cop_row, cop_column = cop_data
                if cop_row is not None and cop_column is not None:
                    ax.plot(
                        cop_column,
                        cop_row,
                        "rx",
                        markersize=10,
                        markeredgewidth=2,
                        label="CoP",
                    )
                    ax.legend(loc="upper right", bbox_to_anchor=(-0.1, 1))
            else:
                # Array of COP points - draw trajectory
                cop_data = np.array(cop_data)
                if len(cop_data) > 0:
                    # Filter out NaN values
                    valid_mask = ~(np.isnan(cop_data[:, 0]) | np.isnan(cop_data[:, 1]))
                    if valid_mask.any():
                        valid_cops = cop_data[valid_mask]
                        cop_rows = valid_cops[:, 0]
                        cop_cols = valid_cops[:, 1]

                        # Draw the COP trajectory line
                        ax.plot(
                            cop_cols,
                            cop_rows,
                            "r.",
                            linewidth=2,
                            alpha=0.7,
                            label="CoP Path",
                        )
                        # Mark start and end points
                        ax.plot(
                            cop_cols[0],
                            cop_rows[0],
                            "rx",
                            markersize=10,
                            label="CoP Start",
                        )
                        # ax.plot(cop_cols[-1], cop_rows[-1], 'ro', markersize=8, label='COP End')
                        ax.legend(loc="upper right", bbox_to_anchor=(-0.1, .65), frameon=False)

        # Overlay zone boundaries if requested
        if show_zones:
            for zone, ((upper_bound, lower_bound), (left_bound, right_bound)) in zones.items():
                if zone == "total_foot":
                    continue  # Skip total foot zone
                if zone == "forefoot":
                    ax.axhline(xmin=0, xmax=.55, y=upper_bound - .5, color='white', linestyle='--', linewidth=2)
                    ax.axhline(y=lower_bound + .5, color='white', linestyle='--', linewidth=2)
                elif zone == "midfoot":
                    ax.axhline(y=lower_bound - .5, color='white', linestyle='--', linewidth=2)
                ax.text(
                    -5,  # to the left of the image
                    (upper_bound + lower_bound) / 2,
                    zone,
                    color='white',
                    fontsize=10,
                    ha='center',
                    va='bottom',
                    backgroundcolor='black'
                )
            ax.axvline(x=5.5, color='white', linestyle='--', linewidth=2)
            ax.text(2.5, -1.5, "medial", color='white', fontsize=10, ha='center', va='bottom', backgroundcolor='black')
            ax.text(8, -1.5, "lateral", color='white', fontsize=10, ha='center', va='bottom', backgroundcolor='black')

        if flip:
            ax.invert_xaxis()

        # Save the plot
        if is_lambda:
            # In lambda environment, return image bytes in a buffer
            buffer = BytesIO()
            fig.savefig(buffer, format='png', dpi=150, bbox_inches="tight")
            buffer.seek(0)  # Reset buffer position to start
            return buffer  # Return the buffer containing image bytes
        elif output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            print(f"Single frame image has been saved to {output_path}")
    finally:
        # Always close the figure if show_plot is False, even if an error occurred
        if not show_plot:
            plt.close(fig)