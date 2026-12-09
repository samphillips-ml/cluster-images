#!/bin/bash
#SBATCH --job-name=pf_export
#SBATCH --output=presentation_figures/export/export_%j.log
#SBATCH --error=presentation_figures/export/export_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --partition=Orion
export OMP_NUM_THREADS=4
cd /users/sphill86/old_projects/simulation-arctic-pfas
source .pfas-sim/bin/activate
python -u presentation_figures/export/export_hero.py
