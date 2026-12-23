
from config.system_config import validate_configuration

def main():
    validate_configuration()

    print("=" * 60)
    print("EV CHARGING STATION ENERGY MANAGEMENT SYSTEM")
    print("=" * 60)

    print("Configuration validation: PASSED")
    print(f"Simulation duration: 7 days")
    print(f"Simulation intervals: 168")
    print(f"Historical dataset size: 2160")
    print(f"Forecast horizon: 24 hours")
    print(f"GA chromosome length: 144")

    print("=" * 60)
    print("Project initialisation completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
