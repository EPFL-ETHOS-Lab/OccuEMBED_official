import csv
import os
import sys
import pandas as pd
import pytz

def load_dataset_from_csv(path_csv):
    """Loads dataset into memory from csv file"""
    # Open the csv file, need to specify the encoding for python3
    try:
        # Attempt to load the CSV file into a DataFrame
        df = pd.read_csv(file_path)
        #print("File loaded successfully!")
        return df
    except FileNotFoundError:
        # This exception is raised if the file does not exist at the specified path
        print("Error: The file was not found at the specified path. Please check the file path and try again.")

def process_time_indices(df, date_column, set_idx=True, timezone=None, frequency=None):
    # Convert the date column to standard datetime format, use another colunmn
    df['Timestamp'] = pd.to_datetime(df[date_column])
    
    # For the case of California, use 'America/Los_Angeles'
    if timezone is not None:
        try:
            # Check if the timezone is valid
            if timezone not in pytz.all_timezones:
                raise ValueError(f"The timezone '{timezone}' is not recognized. Please provide a valid timezone.")

            # Convert to the specified timezone
            df[date_column] = df[date_column].dt.tz_localize('UTC').dt.tz_convert(timezone)
        except Exception as e:
            print(f"An error occurred while converting to timezone: {e}")
            return

    if frequency is not None:
        try:
            # Resample the DataFrame based on the specified frequency
            # The mean is used here as an example aggregation function; you may need to adjust this based on your data
            df = df.set_index(date_column).resample(frequency).mean().reset_index()
        except Exception as e:
            print(f"An error occurred while resampling: {e}")
            return

    return df

class BaseDataset:
    def __init__(self, country_code, loca_code, tz_input):
        self.df = pd.DataFrame(columns=['Datetime', 'P_light', 'P_mel', 'P_hvac', 'E_total', 'N_occup', 'T_ext', 'I_sol'])
        # Library "Holidays" requires location codes from ISO 3166
        self.country = country_input
        self.location = loca_input
        self.tz_input = tz_input


    def load_data(self, file_path, date_column):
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

    def process_time_series(self, date_column, timezone=None, frequency=None):
        # Use the process_time_series function or similar
        # Convert the date column to standard datetime format, use another colunmn
        df = self.source_df.copy()
        df['Timestamp'] = pd.to_datetime(df[date_column])

        # For the case of California, use 'America/Los_Angeles'
        if timezone is not None:
            try:
                # Check if the timezone is valid
                if timezone not in pytz.all_timezones:
                    raise ValueError(f"The timezone '{timezone}' is not recognized. Please provide a valid timezone.")

                # Convert to the specified timezone
                df[date_column] = df[date_column].dt.tz_localize('UTC').dt.tz_convert(timezone)
            except Exception as e:
                print(f"An error occurred while converting to timezone: {e}")
                return

        if frequency is not None:
            try:
                # Resample the DataFrame based on the specified frequency
                # The mean is used here as an example aggregation function; you may need to adjust this based on your data
                df = df.set_index(date_column).resample(frequency).mean().reset_index()
            except Exception as e:
                print(f"An error occurred while resampling: {e}")
                return



    def generate_calendar_features(self, add_holiday=True):
        self.df['Datetime'] = pd.to_datetime(self.df['Datetime'])
        self.df.set_index('Datetime', inplace=True)

        # Weekday and weekend
        self.df['Weekday'] = self.df.index.weekday
        self.df['Is_weekend'] = self.df['Weekday'].apply(lambda x: 1 if x >= 5 else 0)

        # Holidays
        if add_calendar:
            cal = Calendar()
            holidays = cal.holidays(start=self.df.index.min(), end=self.df.index.max())
            self.df['Is_holiday'] = self.df.index.isin(holidays).astype(int)

    def divide_dataset(self, start_date, end_date):
        # This function divides the dataset based on the provided start and end dates
        return self.df[start_date:end_date]

    def normalize_data(self):
        # Example normalization using Min-Max scaling
        for column in self.df.columns:
            if self.df[column].dtype == 'float64' or self.df[column].dtype == 'int64':
                self.df[column] = (self.df[column] - self.df[column].min()) / (self.df[column].max() - self.df[column].min())



def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press ⌘F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
