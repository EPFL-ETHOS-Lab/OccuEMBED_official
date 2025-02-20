# OccuLEED: Occupancy-Driven Building Energy Modeling

OccuLEED is a deep learning framework for modeling building energy consumption based on occupancy patterns. It uses a probabilistic approach to model both occupancy-driven loads and HVAC system behavior.

## Features

- Probabilistic occupancy modeling using Gaussian Mixture Models (GMM)
- Separate modeling of plug loads, lighting, and HVAC systems
- Support for both occupancy-only and full HVAC modeling
- Stochastic occupancy generation for robust training
- Built-in visualization tools for model analysis

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/OccuLEED_official.git
cd OccuLEED_official
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
occuLEED/
├── config/                 # Configuration files
│   ├── model_config_hvac.yaml
│   └── model_config_occuonly.yaml
├── examples/              # Example scripts
│   ├── train_model.py
│   └── test_model.py
├── occuLEED/             # Main package
│   ├── layers/           # Neural network layers
│   ├── losses/           # Loss functions
│   ├── models/           # Model architectures
│   └── utils/            # Utility functions
└── data/                 # Data directory (not included)
```

## Usage

### Configuration

The model behavior is controlled by YAML configuration files in the `config/` directory:

- `model_config_hvac.yaml`: Configuration for the full model with HVAC capabilities
- `model_config_occuonly.yaml`: Configuration for the occupancy-only model

Key configuration parameters include:

```yaml
model:
  use_hvac: true/false           # Enable/disable HVAC modeling
  occupancy_levels: [0, 1/3, 2/3, 1]  # Discrete occupancy levels
  init_const_plug: 0.1           # Initial plug load constant
  init_const_lighting: 0.05      # Initial lighting constant
  hidden_dims: [64, 32]          # Hidden layer dimensions

training:
  learning_rate: 0.003
  num_epochs: 5
  batch_size: 32
  sequence_length: 6
  stride: 1
```

### Training

To train the model:

```bash
python examples/train_model.py
```

The script will:
1. Load configuration from YAML
2. Prepare training and validation datasets
3. Initialize model components
4. Train the model for the specified number of epochs
5. Save the trained model

### Inference

To run inference on test data:

```bash
python examples/test_model.py
```

This will:
1. Load a trained model
2. Run inference on test data
3. Generate visualization plots for:
   - Occupancy predictions
   - Energy consumption breakdown
   - Model performance metrics

## Data Format

The model expects input data in CSV format with the following columns:

- `timestamp`: Datetime index
- `occupant_count`: Raw occupant count
- `energy`: Energy consumption in kWh
- `temperature`: Outdoor temperature
- `irradiance`: Solar irradiance
- Additional features as needed

## Model Architecture

The framework consists of several key components:

1. **Occupancy Generator**: Generates stochastic occupancy patterns based on reference schedules
2. **Load Disaggregator**: Decomposes energy consumption into:
   - Plug loads (occupancy-driven)
   - Lighting loads (occupancy-driven)
   - HVAC loads (temperature and occupancy-driven)
   - Residual components
3. **Loss Function**: Uses GMM-based likelihood for probabilistic modeling

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{occuLEED2025,
  title={OccuLEED: A Deep Learning Framework for Occupancy-Driven Building Energy Modeling},
  author={Your Name},
  journal={TBD},
  year={2025}
}
```
