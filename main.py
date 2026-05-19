import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.cluster import MeanShift, SpectralClustering
from sklearn.preprocessing import StandardScaler
from scipy.stats import skew
import seaborn as sns
import os

class AutonomousTelemetryPipeline:

    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        self.cleaned_df = None
        self.filtered_df = None

    # ==========================================================
    # DATA INGESTION MODULE
    # ==========================================================
    def ingest_data(self):

        try:
            self.df = pd.read_csv(self.filepath)

            print("==================================================")
            print("DATASET SUCCESSFULLY LOADED")
            print("==================================================")
            print(self.df.head())

        except FileNotFoundError:
            print("ERROR: Dataset file not found.")

        except Exception as e:
            print(f"DATA INGESTION ERROR: {e}")

    # ==========================================================
    # DATA CLEANING MODULE
    # ==========================================================
    def clean_dataset(self):

        try:

            self.cleaned_df = self.df.copy()

            print("\n==================================================")
            print("INITIAL DATASET SHAPE")
            print("==================================================")
            print(self.cleaned_df.shape)

            # ----------------------------------------------
            # REMOVE DUPLICATES
            # ----------------------------------------------
            duplicates_before = self.cleaned_df.duplicated().sum()

            self.cleaned_df.drop_duplicates(inplace=True)

            duplicates_after = self.cleaned_df.duplicated().sum()

            print("\nDuplicates Removed:")
            print(duplicates_before - duplicates_after)

            # ----------------------------------------------
            # CONVERT NUMERIC COLUMNS
            # ----------------------------------------------
            numeric_columns = [
                'obstacle_distance_m',
                'relative_speed_mps',
                'num_obstacles',
                'lane_offset_m',
                'traffic_density_veh_per_km',
                'risk_probability',
                'road_curvature_1pm',
                'road_width_m',
                'speed_limit_kmh',
                'ego_speed_mps',
                'ego_acceleration_mps2',
                'steering_angle_deg',
                'yaw_rate_rads',
                'throttle_position',
                'brake_pressure',
                'visibility_range_m'
            ]

            for column in numeric_columns:

                self.cleaned_df[column] = pd.to_numeric(
                    self.cleaned_df[column],
                    errors='coerce'
                )

            # ----------------------------------------------
            # HANDLE MISSING VALUES
            # ----------------------------------------------
            missing_before = self.cleaned_df.isnull().sum().sum()

            self.cleaned_df.dropna(inplace=True)

            missing_after = self.cleaned_df.isnull().sum().sum()

            print("\nMissing Values Removed:")
            print(missing_before - missing_after)

            print("\n==================================================")
            print("CLEANED DATASET SHAPE")
            print("==================================================")
            print(self.cleaned_df.shape)

        except Exception as e:
            print(f"DATA CLEANING ERROR: {e}")

    # ==========================================================
    # FEATURE ENGINEERING MODULE
    # ==========================================================
    def feature_engineering(self):

        try:

            # ----------------------------------------------
            # VELOCITY CONVERSION
            # ----------------------------------------------
            self.cleaned_df['velocity_kmh'] = (
                self.cleaned_df['ego_speed_mps'] * 3.6
            )

            # ----------------------------------------------
            # STEERING TO VELOCITY RATIO
            # ----------------------------------------------
            self.cleaned_df['steering_velocity_ratio'] = (
                self.cleaned_df['steering_angle_deg'] /
                (self.cleaned_df['velocity_kmh'] + 1)
            )

            # ----------------------------------------------
            # DRIVING STABILITY INDEX
            # ----------------------------------------------
            self.cleaned_df['driving_stability_index'] = (
                np.abs(self.cleaned_df['lane_offset_m']) +
                np.abs(self.cleaned_df['yaw_rate_rads']) +
                self.cleaned_df['risk_probability']
            )

            # ----------------------------------------------
            # YAW TO STEERING INTERACTION
            # ----------------------------------------------
            self.cleaned_df['yaw_steering_interaction'] = (
                self.cleaned_df['yaw_rate_rads'] *
                self.cleaned_df['steering_angle_deg']
            )

            # ----------------------------------------------
            # UNIQUE FILTER LOGIC
            # ----------------------------------------------
            self.filtered_df = self.cleaned_df[
                (
                    self.cleaned_df['velocity_kmh']
                    >
                    self.cleaned_df['velocity_kmh'].median()
                )
                &
                (
                    self.cleaned_df['risk_probability']
                    > 0.45
                )
            ].copy()

            print("\n==================================================")
            print("FEATURE ENGINEERING COMPLETE")
            print("==================================================")

            print(self.filtered_df.head())

        except Exception as e:
            print(f"FEATURE ENGINEERING ERROR: {e}")

    # ==========================================================
    # DESCRIPTIVE STATISTICS MODULE
    # ==========================================================
    def descriptive_statistics(self):

        try:

            numerical_df = self.filtered_df.select_dtypes(
                include=np.number
            )

            statistics_df = pd.DataFrame({
                'Mean': numerical_df.mean(),
                'Median': numerical_df.median(),
                'StandardDeviation': numerical_df.std(),
                'Variance': numerical_df.var(),
                'Skewness': numerical_df.apply(skew)
            })

            print("\n==================================================")
            print("DESCRIPTIVE STATISTICS")
            print("==================================================")

            print(statistics_df)

            statistics_df.to_csv(
                "outputs/descriptive_statistics.csv"
            )

        except Exception as e:
            print(f"STATISTICAL ANALYSIS ERROR: {e}")

    # ==========================================================
    # CORRELATION ANALYSIS MODULE
    # ==========================================================
    def correlation_analysis(self):

        try:

            correlation_columns = [
                'steering_angle_deg',
                'velocity_kmh',
                'yaw_rate_rads',
                'risk_probability',
                'driving_stability_index',
                'yaw_steering_interaction'
            ]

            correlation_matrix = (
                self.filtered_df[correlation_columns]
                .corr()
            )

            print("\n==================================================")
            print("CORRELATION MATRIX")
            print("==================================================")

            print(correlation_matrix)

            plt.figure(figsize=(10, 8))

            sns.heatmap(
                correlation_matrix,
                annot=True,
                cmap='viridis'
            )

            plt.title(
                "Correlation Heatmap of Autonomous Telemetry"
            )

            plt.tight_layout()

            plt.savefig(
                "outputs/correlation_heatmap.png"
            )

            plt.close()

        except Exception as e:
            print(f"CORRELATION ANALYSIS ERROR: {e}")

    # ==========================================================
    # DISTRIBUTION ANALYSIS MODULE
    # ==========================================================
    def distribution_analysis(self):

        try:

            # ----------------------------------------------
            # HISTOGRAM
            # ----------------------------------------------
            plt.figure(figsize=(10, 6))

            plt.hist(
                self.filtered_df['steering_angle_deg'],
                bins=30
            )

            plt.title(
                "Steering Angle Distribution"
            )

            plt.xlabel("Steering Angle (deg)")
            plt.ylabel("Frequency")

            plt.tight_layout()

            plt.savefig(
                "outputs/steering_distribution_histogram.png"
            )

            plt.close()

            # ----------------------------------------------
            # BOXPLOT
            # ----------------------------------------------
            plt.figure(figsize=(8, 6))

            plt.boxplot(
                self.filtered_df['velocity_kmh']
            )

            plt.title(
                "Velocity Distribution Boxplot"
            )

            plt.ylabel("Velocity (km/h)")

            plt.tight_layout()

            plt.savefig(
                "outputs/velocity_boxplot.png"
            )

            plt.close()

            print("\nDistribution analysis completed.")

        except Exception as e:
            print(f"DISTRIBUTION ANALYSIS ERROR: {e}")

    # ==========================================================
    # CLUSTERING MODULE
    # ==========================================================
    def clustering_analysis(self):

        try:

            feature_columns = [
                'steering_angle_deg',
                'velocity_kmh',
                'yaw_rate_rads',
                'driving_stability_index'
            ]

            features = self.filtered_df[feature_columns]

            scaler = StandardScaler()

            scaled_features = scaler.fit_transform(features)

            # ----------------------------------------------
            # MEANSHIFT CLUSTERING
            # ----------------------------------------------
            meanshift_model = MeanShift()

            meanshift_labels = (
                meanshift_model.fit_predict(
                    scaled_features
                )
            )

            self.filtered_df[
                'meanshift_cluster'
            ] = meanshift_labels

            # ----------------------------------------------
            # SPECTRAL CLUSTERING
            # ----------------------------------------------
            spectral_model = SpectralClustering(
                n_clusters=4,
                affinity='nearest_neighbors',
                random_state=42
            )

            spectral_labels = (
                spectral_model.fit_predict(
                    scaled_features
                )
            )

            self.filtered_df[
                'spectral_cluster'
            ] = spectral_labels

            print("\n==================================================")
            print("CLUSTERING COMPLETE")
            print("==================================================")

            print(
                self.filtered_df[
                    [
                        'meanshift_cluster',
                        'spectral_cluster'
                    ]
                ].head()
            )

            # ----------------------------------------------
            # MEANSHIFT VISUALIZATION
            # ----------------------------------------------
            plt.figure(figsize=(10, 7))

            scatter = plt.scatter(
                self.filtered_df['velocity_kmh'],
                self.filtered_df['steering_angle_deg'],
                c=self.filtered_df['meanshift_cluster']
            )

            plt.title(
                "MeanShift Steering vs Velocity Clustering"
            )

            plt.xlabel("Velocity (km/h)")
            plt.ylabel("Steering Angle (deg)")

            plt.colorbar(scatter)

            plt.tight_layout()

            plt.savefig(
                "outputs/meanshift_clustering.png"
            )

            plt.close()

            # ----------------------------------------------
            # SPECTRAL VISUALIZATION
            # ----------------------------------------------
            plt.figure(figsize=(10, 7))

            scatter = plt.scatter(
                self.filtered_df['velocity_kmh'],
                self.filtered_df['yaw_rate_rads'],
                c=self.filtered_df['spectral_cluster']
            )

            plt.title(
                "Spectral Clustering of Yaw Rate vs Velocity"
            )

            plt.xlabel("Velocity (km/h)")
            plt.ylabel("Yaw Rate")

            plt.colorbar(scatter)

            plt.tight_layout()

            plt.savefig(
                "outputs/spectral_clustering.png"
            )

            plt.close()

        except Exception as e:
            print(f"CLUSTERING ERROR: {e}")

    # ==========================================================
    # ANIMATION MODULE
    # ==========================================================
    def animated_visualizations(self):

        try:

            # ----------------------------------------------
            # ANIMATED STEERING TREND
            # ----------------------------------------------
            fig, ax = plt.subplots(figsize=(10, 6))

            x_data = (
                self.filtered_df['velocity_kmh']
                .values[:150]
            )

            y_data = (
                self.filtered_df['steering_angle_deg']
                .values[:150]
            )

            line, = ax.plot([], [])

            ax.set_xlim(
                np.min(x_data),
                np.max(x_data)
            )

            ax.set_ylim(
                np.min(y_data),
                np.max(y_data)
            )

            ax.set_title(
                "Animated Steering Angle Trend"
            )

            ax.set_xlabel("Velocity (km/h)")
            ax.set_ylabel("Steering Angle")

            def update_line(frame):

                line.set_data(
                    x_data[:frame],
                    y_data[:frame]
                )

                return line,

            animation = FuncAnimation(
                fig,
                update_line,
                frames=len(x_data),
                interval=50
            )

            animation.save(
                "outputs/animated_steering_trend.gif",
                writer=PillowWriter(fps=15)
            )

            plt.close()

            # ----------------------------------------------
            # ANIMATED HISTOGRAM
            # ----------------------------------------------
            fig, ax = plt.subplots(figsize=(10, 6))

            histogram_values = (
                self.filtered_df['velocity_kmh']
                .values[:250]
            )

            def update_histogram(frame):

                ax.clear()

                ax.hist(
                    histogram_values[:frame + 1],
                    bins=20
                )

                ax.set_title(
                    "Animated Velocity Distribution"
                )

                ax.set_xlabel("Velocity (km/h)")
                ax.set_ylabel("Frequency")

            histogram_animation = FuncAnimation(
                fig,
                update_histogram,
                frames=100,
                interval=50
            )

            histogram_animation.save(
                "outputs/animated_velocity_distribution.gif",
                writer=PillowWriter(fps=15)
            )

            plt.close()

            print("\nAnimated visualizations created.")

        except Exception as e:
            print(f"ANIMATION ERROR: {e}")

    # ==========================================================
    # EXPORT CLEANED DATASET
    # ==========================================================
    def export_cleaned_dataset(self):

        try:

            self.filtered_df.to_csv(
                "data/dataset_cleaned.csv",
                index=False
            )

            print("\nCleaned dataset exported.")

        except Exception as e:
            print(f"EXPORT ERROR: {e}")

# ==============================================================
# MAIN EXECUTION
# ==============================================================

if __name__ == "__main__":

    # ----------------------------------------------------------
    # CREATE OUTPUT DIRECTORIES
    # ----------------------------------------------------------
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # ----------------------------------------------------------
    # INITIALIZE PIPELINE
    # ----------------------------------------------------------
    pipeline = AutonomousTelemetryPipeline(
        "data/dataset_original.csv"
    )

    # ----------------------------------------------------------
    # EXECUTE PIPELINE
    # ----------------------------------------------------------
    pipeline.ingest_data()

    pipeline.clean_dataset()

    pipeline.feature_engineering()

    pipeline.descriptive_statistics()

    pipeline.correlation_analysis()

    pipeline.distribution_analysis()

    pipeline.clustering_analysis()

    pipeline.animated_visualizations()

    pipeline.export_cleaned_dataset()

    print("\n==================================================")
    print("AUTONOMOUS VEHICLE TELEMETRY PIPELINE COMPLETE")
    print("==================================================")