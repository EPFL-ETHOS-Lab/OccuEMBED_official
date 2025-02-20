import csv
import os
import sys
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.subplots as sp
import plotly.express as px
import pytz
import stumpy
from sklearn.tree import DecisionTreeRegressor, _tree
import holidays



class BaseDataset:
    def __init__(self, country_code, loca_code, tz_input):

        self.df = pd.DataFrame(columns=['Datetime', 'P_light', 'P_mel', 'P_hvac', 'E_total', 'N_occu', 'T_ext', 'I_sol'])
        # Library "Holidays" requires location codes from ISO 3166
        self.country = country_code # "US"
        self.location = loca_code #"CA"
        self.timezone = tz_input
        self.proce_df = None
        self.source_df = None
        self.split_dates = None


    def load_data(self, file_path):
        """Loads dataset into memory from csv file"""
        # Open the csv file, need to specify the encoding for python3
        try:
            # Attempt to load the CSV file into a DataFrame
            source_df = pd.read_csv(file_path)
            #print("File loaded successfully!")
            self.source_df = source_df

        except FileNotFoundError:
            # This exception is raised if the file does not exist at the specified path
            print("Error: The file was not found at the specified path. Please check the file path and try again.")

    def process_time_series(self, date_column, raw_df=None, frequency="H"):
        # Use the process_time_series function or similar
        # Convert the date column to standard datetime format, use another colunmn
        df = raw_df.copy() if raw_df is not None else self.source_df.copy()
        df['Datetime'] = pd.to_datetime(df[date_column])

        # For the case of California, use 'America/Los_Angeles'
        if self.timezone is not None:
            try:
                # Check if the timezone is valid
                if self.timezone not in pytz.all_timezones:
                    raise ValueError(f"The timezone '{self.timezone}' is not recognized. Please provide a valid timezone.")

                # Convert to the specified timezone
                df['Datetime'] = df['Datetime'].dt.tz_localize('UTC').dt.tz_convert(self.timezone).dt.tz_localize(None)
            except Exception as e:
                print(f"An error occurred while converting to timezone: {e}")
                return

        if frequency is not None:
            try:
                # Resample the DataFrame based on the specified frequency
                # The mean is used here as an example aggregation function; you may need to adjust this based on your data
                df = df.set_index('Datetime').resample(frequency).mean().reset_index()
                df = df.set_index('Datetime')
            except Exception as e:
                print(f"An error occurred while resampling: {e}")
                return

        if raw_df is not None:
            return df
        else:
            self.proce_df = df

    def generate_target_data(self):
        # This function has to be customized according to the format of each specific dataset
        pass

    def generate_calendar_features(self, category=False):
        #self.df['Datetime'] = pd.to_datetime(self.df['Datetime'])
        self.df.set_index('Datetime', inplace=True)

        # Convert full names to codes
        country_code = self.country
        region_code = self.location

        # Weekday and weekend
        self.df['Weekday'] = self.df.index.weekday
        self.df['Is_weekend'] = self.df['Weekday'].apply(lambda x: 1 if x >= 5 else 0)

        # Holidays
        if region_code:
            country_holidays = holidays.CountryHoliday(country_code, subdiv=region_code, years=self.df.index.year.unique())
        else:
            country_holidays = holidays.CountryHoliday(country_code, years=self.df.index.year.unique())

        self.df['Is_holiday'] = self.df.index.isin(country_holidays).astype(int)
        self.df['HourofDay'] = self.df.index.hour

        if category == True:
            # Add Day_type column
            self.df['Day_type'] = 'Weekday'
            self.df.loc[(self.df['Is_weekend'] == 1) | (self.df['Is_holiday'] == 1), 'Day_type'] = 'NonWorking'
            self.df['Day_type_binary'] = self.df['Day_type'].map({'Weekday': 1, 'NonWorking': 0})


    def plot_time_series_subplots(self, series_list, title_list):
        '''
        # Let's say mp_values, mp_indices are the results of calculating the matrix profile
        mp_values, mp_indices = self.matrix_profile_energy(column='E_total', m=24)
        time_series_1 = pd.Series(mp_values['E_total'], index=self.df.index)
        time_series_2 = pd.Series(mp_indices['E_total'], index=self.df.index)
        time_series_3 = self.df['E_total']

        series_list = [time_series_1, time_series_2, time_series_3]
        title_list = ['Matrix Profile Values of E_total', 'Matrix Profile Indices of E_total', 'E_total Over Time']
        '''

        assert all(isinstance(i, pd.Series) for i in series_list), "All inputs must be pandas Series."

        fig = sp.make_subplots(rows=len(series_list), cols=1)

        # Plot time series data for each series
        for i in range(len(series_list)):
            fig.add_trace(go.Scatter(x=series_list[i].index, y=series_list[i],
                                     mode='lines', name=title_list[i]), row=i + 1, col=1)

        fig.update_layout(height=200 * len(series_list), title_text="Subplots")
        fig.show()

    def plot_heatmap_and_day_markers(self, column='E_total'):
        assert column in self.df.columns, f"{column} is not a column in the DataFrame"

        df = self.df.copy()
        df['Hour'] = df.index.hour
        df['Date'] = df.index.date

        # Create 2-D heatmap of energy usage
        hx = px.density_heatmap(df, x='Date', y='Hour', z=column,
                                nbinsx=141, nbinsy=24,
                                color_continuous_scale='thermal',
                                title=column + ' Heatmap')

        fig = sp.make_subplots(rows=2, cols=1, shared_xaxes=True,
                               subplot_titles=(column + ' Heatmap', 'Holidays and Weekends'),
                               row_heights=[0.8, 0.05], vertical_spacing=0.1)

        # Add heatmap trace
        for i in range(len(hx.data)):
            fig.add_trace(hx.data[i], row=1, col=1)

        weekend_dates = df.loc[df['Is_weekend'] == 1].Date.unique()
        holiday_dates = df.loc[df['Is_holiday'] == 1].Date.unique()

        for date in weekend_dates:
            fig.add_shape(type="rect",
                          xref="x", yref="paper",
                          x0=date, y0=0,
                          x1=date, y1=1,
                          fillcolor="yellow",
                          layer="below",
                          opacity=0.3,
                          line=dict(width=0),
                          row=2, col=1)

        for date in holiday_dates:
            fig.add_shape(type="rect",
                          xref="x", yref="paper",
                          x0=date, y0=0,
                          x1=date, y1=1,
                          fillcolor="green",
                          layer="below",
                          opacity=0.3,
                          line=dict(width=0),
                          row=2, col=1)

        fig.update_layout(height=800, xaxis_title='Day', yaxis_title='Hour')

        fig.show()

    def get_plot_daily_quantiles(self, column='E_total', q1=0.1, q2=0.5, q3=0.9):
        assert "E_total" in self.df.columns, "'E_total' is not a column in the DataFrame"
        assert "Is_holiday" in self.df.columns, "'Is_holiday' is not a column in the DataFrame"
        assert "Is_weekend" in self.df.columns, "'Is_weekend' is not a column in the DataFrame"

        dates = np.unique(self.df.index.date)
        daily_stats_dict = {"Date": dates}

        for quantile in [q1, q2, q3]:
            daily_quantile = []
            for date in dates:
                day_data = self.df[self.df.index.date == date][column]
                daily_quantile.append(day_data.quantile(quantile))

            daily_stats_dict[f'quantile_{int(quantile * 100)}'] = daily_quantile

        self.daily_stats = {column: pd.DataFrame(daily_stats_dict)}
        self.daily_stats[column].set_index('Date', inplace=True)

        # Plot quantiles
        figs = sp.make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,  # Adjust spacing between subplots
            subplot_titles=(f"{int(q1 * 100)}% Quantile", f"{int(q2 * 100)}% Quantile", f"{int(q3 * 100)}% Quantile")
        )

        for i, col in enumerate(self.daily_stats[column].columns):
            trace = go.Scatter(
                x=self.daily_stats[column].index,
                y=self.daily_stats[column][col],
                mode='lines+markers',
                marker=dict(size=6),
                name=col,
                hovertemplate="%{y:.4f}<extra></extra>",
            )
            figs.add_trace(trace, row=i + 1, col=1)

        figs.update_layout(height=800, title_text="Daily Energy Consumption Quantiles", autosize=True)

        # Highlight weekends and holidays
        for date in self.daily_stats[column].index:
            if self.df.loc[self.df.index.date == date, 'Is_weekend'].any():
                fillcolor = "lightgrey"
            elif self.df.loc[self.df.index.date == date, 'Is_holiday'].any():
                fillcolor = "salmon"
            else:
                continue
            figs.add_shape(type="rect",
                           xref="x", yref="paper",
                           x0=date, y0=0, x1=date + pd.Timedelta(days=1), y1=1,
                           fillcolor=fillcolor, opacity=0.5, layer="below", line_width=0)
        figs.show()

    def plot_violin_distribution(self, column_name='E_total'):
        # Filter data for weekdays, weekends, and holidays
        weekday_data = self.daily_stats[column_name][self.df['Weekday'] == 1]
        nonworking_data = self.daily_stats[column_name][(self.df['Is_weekend'] == 1) | (self.df['Is_holiday'] == 1)]

        fig = go.Figure()

        # Add weekday data violin
        fig.add_trace(go.Violin(y=weekday_data, name='Weekdays',
                                box_visible=True, line_color='blue'))

        # Add nonworking data violin
        fig.add_trace(go.Violin(y=nonworking_data, name='Weekends/Holidays',
                                box_visible=True, line_color='red'))

        # Update layout
        fig.update_layout(title=f'Value Distribution on {column_name}',
                          yaxis_title=column_name,
                          xaxis_title='Day Type',
                          violinmode='group')
        fig.show()

    def categorize_days(self, threshold, column = 'E_total', quantile_column = 'quantile_90'):
        """
        Categorize days as 'Weekday' or 'Nonworking' based on the 95% quantile value.

        Args:
        threshold (float): The threshold value for categorizing days.
        quantile_column (str): The column name where the 95% quantile values are stored.
        """
        # Apply the threshold to categorize days
        self.df['Day_type'] =self.df.apply(
            lambda row: 'Weekday' if self.daily_stats[column].loc[row.name.date(), quantile_column] > threshold else 'NonWorking', axis=1)

        # Create a binary column based on 'Day_type'
        self.df['Day_type_binary'] = self.df['Day_type'].map({'Weekday': 1, 'NonWorking': 0})

    def plot_distribution(self, column_name='N_occu'):
        """Plot a probability histogram and cumulative probability curve for a specified column."""
        data = self.df[column_name].dropna()  # Ensure no NaN values interfere with the plot

        # Create the probability histogram
        hist_data = np.histogram(data, bins=np.arange(data.max() + 2) - 0.5, density=True)
        hist_x = hist_data[1]
        hist_y = hist_data[0]

        fig = go.Figure()

        # Add histogram trace
        fig.add_trace(go.Bar(
            x=hist_x[:-1],  # x is the bin edges, so take up to the second last element
            y=hist_y,
            name='Probability Histogram',
            marker=dict(color='blue'),
            opacity=0.75
        ))

        # Calculate the CDF
        cdf_y = np.cumsum(hist_y) * np.diff(hist_x + [0])  # Adjust diff to align the bin widths

        # Add CDF trace
        fig.add_trace(go.Scatter(
            x=hist_x[:-1],
            y=cdf_y,
            mode='lines+markers',
            name='Cumulative Distribution',
            marker=dict(color='red')
        ))

        # Update layout
        fig.update_layout(
            title=f'Distribution of {column_name}',
            xaxis_title=column_name,
            yaxis_title='Probability',
            barmode='overlay'
        )

        # Show the figure
        fig.show()

    def normalize_occupancy(self, max_value, column_name='N_occu', ratio_name = 'R_occu'):
        """
        Normalize the occupant counts to occupancy ratios within a DataFrame.

        Args:
        df (pd.DataFrame): The DataFrame containing the data.
        column_name (str): The name of the column with occupant counts.
        max_value (int or float): The maximal value for normalization, get it by observing the histogram of the true occupant counts. Counts above this are set to 1.

        Returns:
        pd.Series: A Series containing the normalized occupancy ratios.
        """
        # Copy the column to avoid altering the original data
        normalized_data = self.df[column_name].copy()

        # Normalize values by max_value, capping values above max_value to 1
        normalized_data = normalized_data / max_value
        normalized_data[normalized_data > 1] = 1  # Cap values at 1
        self.df[ratio_name] = normalized_data

    @property
    # Daily profile segmentation
    def segment_hours(self):
        df_weekdays = self.df[self.df.index.weekday < 5].dropna()
        X = df_weekdays.index.hour.values.reshape(-1, 1)  # Hour of the day
        y = df_weekdays['E_total'].values  # Energy readings

        # Fitting the Decision Tree
        tree = DecisionTreeRegressor(min_samples_leaf=2 / 24, ccp_alpha=0.05)
        tree.fit(X, y)

        return self.extract_tree_thresholds(tree)

    @staticmethod
    def extract_tree_thresholds(tree):
        """Extract decision thresholds from a trained regression tree."""
        tree_ = tree.tree_
        thresholds = tree_.threshold
        seg_hours = sorted([t for t in thresholds if t != _tree.TREE_UNDEFINED])
        seg_hours = [0]+ seg_hours
        return seg_hours


    def plot_daily_profile_segmentation(self):
        df_weekdays = self.df[self.df.index.weekday < 5]
        hourly_means = df_weekdays.groupby(df_weekdays.index.hour)['E_total'].mean()
        hourly_std = df_weekdays.groupby(df_weekdays.index.hour)['E_total'].std()

        fig = go.Figure()

        # Mean daily profile
        fig.add_trace(go.Scatter(x=np.arange(24), y=hourly_means,
                                 mode='lines',
                                 name='Average Hourly Consumption',
                                 line=dict(color='blue')))

        # Shaded region for variance
        fig.add_trace(go.Scatter(x=np.concatenate([np.arange(24), np.arange(24)[::-1]]),
                                 y=np.concatenate([hourly_means - hourly_std, (hourly_means + hourly_std)[::-1]]),
                                 fill='toself',
                                 fillcolor='rgba(0,100,200,0.2)',
                                 line=dict(color='rgba(255,255,255,0)'),
                                 name='1 Std. Deviation'))

        # Dotted lines for segmented intervals
        for hour in self.segment_hours:
            fig.add_shape(type="line",
                          x0=hour, y0=0, x1=hour, y1=df_weekdays.max()['E_total'],
                          line=dict(color="Red", width=2, dash="dot"))

        fig.update_layout(title="Average Daily Profile with Hourly Variance",
                          xaxis_title="Hour of the Day",
                          yaxis_title="Energy Consumption (kWh)")

        fig.show()
        # fig.write_html("hourly_seg.html")

    def plot_energy_weather_relationship(self, x_var, y_var):
        assert x_var in ['T_ext', 'I_sol'], "x_var should be either 'T_ext' or 'I_sol'"

        # Create a segment_hour column
        self.df['segment_hour'] = [np.max(np.where(h >= np.array(self.segment_hours))) for h in self.df.index.hour]

        # Add weekdays, weekends and holidays
        weekdays = list(range(5)) + ['weekends', 'holidays']

        segment_hours = sorted(self.df['segment_hour'].unique())

        fig = sp.make_subplots(rows=len(weekdays), cols=len(segment_hours),
                            subplot_titles=[f'{wd} {sh}' for wd in weekdays for sh in segment_hours])

        for i, weekday in enumerate(weekdays, start=1):
            for j, seg_hour in enumerate(segment_hours, start=1):
                if weekday == 'weekends':
                    df_sub = self.df.loc[(self.df.index.weekday >= 5) & (self.df['segment_hour'] == seg_hour)]
                elif weekday == 'holidays':
                    df_sub = self.df.loc[self.df['Is_holiday'] & (self.df['segment_hour'] == seg_hour)]
                else:
                    df_sub = self.df.loc[(self.df.index.weekday == weekday) & (self.df['segment_hour'] == seg_hour)]

                if not df_sub.empty:
                    fig.add_scatter(x=df_sub[x_var], y=df_sub[y_var], mode='markers', name=f'{weekday} {seg_hour}',
                                    row=i, col=j)

        fig.update_layout(height=2000, title_text=f"Energy Consumption vs {x_var}")
        fig.show()

    # input date format ('yyyy-mm-dd')
    def plot_weekly_sample(self, left_y_columns, right_y_column, date=None, year=None, week_of_year=None,
                                     base_font_size=26, title_scale=1.2, legend_scale=0.8):
        assert all(col in self.df.columns for col in
                   left_y_columns + [right_y_column]), "Some columns are not in the DataFrame"

        if date is not None:
            # Convert date to datetime object if it's a string
            date = pd.to_datetime(date) if isinstance(date, str) else date

            # Calculate the date range for the specified date
            start_date = date - pd.Timedelta(days=date.weekday())
            end_date = start_date + pd.Timedelta(weeks=1)
        else:
            # Calculate the date range for the specified week_of_year
            year = year if year is not None else self.df.index[
                0].year  # If year is not specified, use first record's year
            assert week_of_year is not None, "Both date and week_of_year are not provided"

            start_date = pd.to_datetime(f'{year}-{week_of_year}-1', format="%Y-%W-%w")
            end_date = start_date + pd.Timedelta(weeks=1)

        df_plot = self.df.loc[start_date:end_date]

        # Create initial figure
        fig = sp.make_subplots(specs=[[{"secondary_y": True}]])

        for col in left_y_columns:
            fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot[col], name=col), secondary_y=False)

        fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot[right_y_column], name=right_y_column), secondary_y=True)

        # Set x-axis title
        fig.update_xaxes(title_text='Date')

        # Set fig properties
        fig.update_layout(
            title='LBNL-Bldg 59: Energy Sub-metering & Number of Occupants',
            title_font_size=base_font_size * title_scale,
            legend_title_font_size=base_font_size * legend_scale,
            font=dict(
                size=base_font_size,
            )
        )

        # Set y-axes titles
        fig.update_yaxes(title_text='Hourly Energy Consumption [kWh]', secondary_y=False)
        fig.update_yaxes(title_text='Number of Occupants', secondary_y=True)

        fig.show()

    @property
    def matrix_profile_energy(self, column='E_total', m=24):
        assert column in self.df.columns, f"{column} is not a column in the DataFrame"
        assert type(m) == int and m > 0, "m should be a positive integer"

        series = self.df[column].values
        matrix_profile = stumpy.stump(series, m)

        mp_values = {column: matrix_profile[:, 0]}  # Store matrix profile values in dict
        mp_indices = {column: matrix_profile[:, 1]}  # Store matrix profile indices in dict

        return mp_values, mp_indices

    def set_split_dates(self, train_start, validate_start, test_start, train_end=None, validate_end=None, test_end=None):
        assert "E_total" in self.df.columns, "'E_total' is not a column in the DataFrame"

        # Define the default date values
        dataset_start_date = self.df.index.date.min()
        dataset_end_date = self.df.index.date.max()

        # Fill defaults if not provided
        train_start = dataset_start_date if not train_start else train_start
        test_end = dataset_end_date if not test_end else test_end
        if not train_end:
            train_end = validate_start
        if not validate_end:
            validate_end = test_start

        self.split_dates = {
            "train": {"start": train_start, "end": train_end},
            "validate": {"start": validate_start, "end": validate_end},
            "test": {"start": test_start, "end": test_end},
        }

        print(f"We have set the dates for train, validate, and test periods.")
        for key, value in self.split_dates.items():
            print(f"{key.capitalize()} set - from {value['start']} to {value['end']}")

class LBNLDataset(BaseDataset):
    def load_data(self, file_paths):
        """Overrides load_data method of BaseDataset"""
        df_list = []
        for file_path in file_paths:
            try:
                df = pd.read_csv(file_path)
                df = self.process_time_series(raw_df=df, date_column=df.columns[0], frequency='H')
                df_list.append(df)
            except FileNotFoundError:
                print(f"Error: The file {file_path} was not found. Please check the file path.")

        df_join = df_list[0]
        for df in df_list[1:]:
            df_join = self.join_and_filter_data(df_join, df)

        self.proce_df = df_join

    def join_and_filter_data(self, df_main, df_new):
        """Join two dataframes and filter data within the range of the occupancy dataset"""
        merged_df = pd.merge(df_main, df_new, left_index=True, right_index=True)
        filtered_df = merged_df.loc[df_main.index[0]:df_main.index[-1]]

        return filtered_df

    def generate_target_data(self):
        self.df['Datetime'] = self.proce_df.index
        self.df['P_light'] = self.proce_df['lig_S'].values
        self.df['P_mel'] = self.proce_df['mels_S'].values
        self.df['P_hvac'] = self.proce_df['hvac_S'].values

        self.df['E_total'] = self.df['P_light'].values + self.df['P_mel'].values#+ self.df['P_hvac'].values
        self.df['N_occu'] = self.proce_df['occ_third_south'].values.astype(int) + self.proce_df['occ_fourth_south'].values.astype(
            int)
        self.df['T_ext'] = (self.proce_df['air_temp_set_1'].values + self.proce_df['air_temp_set_2'].values) / 2
        self.df['I_sol'] = self.proce_df['solar_radiation_set_1'].values

class SSIOEDataset(BaseDataset):
    def generate_target_data(self):
        self.df['Datetime'] = self.proce_df.index
        self.df['E_total'] = self.proce_df['ALL_Power'].values
        self.df['N_occu'] = self.proce_df['Occupant_count'].values.astype(int)
        self.df['T_ext'] = self.proce_df['temperature'].values
        self.df['I_sol'] = self.proce_df['shortwave_radiation'].values

class BENCHMARK8760Dataset(BaseDataset):
    def generate_target_data(self):
        self.df['Datetime'] = self.proce_df.index
        self.df['E_total'] = self.proce_df['Electricity'].values
        self.df['N_occu'] = self.proce_df['Occupancy'].values
        self.df['T_ext'] = self.proce_df['Temperature'].values
        self.df['I_sol'] = self.proce_df['CloudCover'].values







# See PyCharm help at https://www.jetbrains.com/help/pycharm/

#%%
