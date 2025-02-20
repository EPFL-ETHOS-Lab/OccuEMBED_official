# OccuEMBED: Occupancy Extraction Merged with Building Energy Disaggregation for Occupant-Responsive Operation at Scale"
OccuEMBED is a deep-learning-based framework enables unsupervised occupancy extraction from the data-driven energy analysis.
## Features

- Stochastic occupancy generation based on reference schedules
- Separate modeling of plug loads, lighting, and HVAC systems, allowimg for load disagggregation from whole-building lumped load metering
- Support for both occupancy-only and full HVAC modeling
- Stochastic occupancy generation for robust training
- Built-in visualization tools for model analysis

## Key dependencies

- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Pomerganate
- Plotly

## Usage

Examples of training and performance benchmarking workflow provided based on the LBNL-Bldg 59 open dataset (https://www.nature.com/articles/s41597-022-01257-x):
- LBNL_test_occuonly.ipynb, for the secnario of "seperate" where occupant-driven loads are metered separately from HVAC loads
- LBNL_test_lumped.ipynb, for the secnario of "lumped" where only whole-building lumped metering is available

Please refer to "data/LBNL-Bldg/total_data.csv" the format of load data. Note the columns ['P_light', 'P_mel', 'P_hvac', 'E_total','E_base','R_occu'] are ground-truth system-level loads and occupancy ratios for evaluation, not required for training and deployment.
Please refer to "source_scchedules/ashrae_office_schedule.csv" for the format of reference schedules.


## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite: (tbd)

