"""
Checkpoint Comparison Script for Progress Report
This script analyzes and compares different training checkpoints
"""

from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob

class CheckpointAnalyzer:
    def __init__(self, project_path):
        """
        Initialize checkpoint analyzer
        Args:
            project_path: Path to training project directory
        """
        self.project_path = project_path
        self.weights_path = os.path.join(project_path, 'weights')
        self.results_csv = os.path.join(project_path, 'results.csv')
        
    def load_training_metrics(self):
        """Load training metrics from results.csv"""
        if not os.path.exists(self.results_csv):
            print(f"❌ Results file not found: {self.results_csv}")
            return None
        
        df = pd.read_csv(self.results_csv)
        df.columns = df.columns.str.strip()  # Remove whitespace from column names
        return df
    
    def plot_training_progress(self, save_path='training_progress.png'):
        """Plot training metrics over epochs"""
        df = self.load_training_metrics()
        if df is None:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Progress Across Checkpoints', fontsize=16, fontweight='bold')
        
        # Plot 1: Loss curves
        ax1 = axes[0, 0]
        if 'train/box_loss' in df.columns:
            ax1.plot(df['epoch'], df['train/box_loss'], label='Box Loss', marker='o')
        if 'train/cls_loss' in df.columns:
            ax1.plot(df['epoch'], df['train/cls_loss'], label='Class Loss', marker='s')
        if 'train/dfl_loss' in df.columns:
            ax1.plot(df['epoch'], df['train/dfl_loss'], label='DFL Loss', marker='^')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Losses')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: mAP scores
        ax2 = axes[0, 1]
        if 'metrics/mAP50(B)' in df.columns:
            ax2.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5', marker='o', color='green')
        if 'metrics/mAP50-95(B)' in df.columns:
            ax2.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', marker='s', color='blue')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('mAP')
        ax2.set_title('Mean Average Precision (Validation)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Precision & Recall
        ax3 = axes[1, 0]
        if 'metrics/precision(B)' in df.columns:
            ax3.plot(df['epoch'], df['metrics/precision(B)'], label='Precision', marker='o', color='purple')
        if 'metrics/recall(B)' in df.columns:
            ax3.plot(df['epoch'], df['metrics/recall(B)'], label='Recall', marker='s', color='orange')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Score')
        ax3.set_title('Precision & Recall')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Learning Rate
        ax4 = axes[1, 1]
        lr_cols = [col for col in df.columns if 'lr' in col.lower()]
        for col in lr_cols:
            ax4.plot(df['epoch'], df[col], label=col, marker='o')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Learning Rate')
        ax4.set_title('Learning Rate Schedule')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Training progress plot saved: {save_path}")
        plt.close()
    
    def compare_checkpoints(self):
        """Compare all available checkpoints"""
        checkpoint_files = glob.glob(os.path.join(self.weights_path, '*.pt'))
        
        if not checkpoint_files:
            print("❌ No checkpoint files found!")
            return
        
        print("\n" + "="*80)
        print("📊 CHECKPOINT COMPARISON REPORT")
        print("="*80)
        
        comparison_data = []
        
        for ckpt_file in sorted(checkpoint_files):
            ckpt_name = os.path.basename(ckpt_file)
            print(f"\n🔍 Analyzing: {ckpt_name}")
            
            try:
                # Load model
                model = YOLO(ckpt_file)
                
                # Get model info
                info = {
                    'Checkpoint': ckpt_name,
                    'File Size (MB)': round(os.path.getsize(ckpt_file) / (1024*1024), 2)
                }
                
                # If it's a trained model, we can get metrics from the results
                # Note: Detailed metrics would come from validation
                
                comparison_data.append(info)
                print(f"   Size: {info['File Size (MB)']} MB")
                
            except Exception as e:
                print(f"   ⚠️ Error loading: {e}")
        
        # Create comparison table
        if comparison_data:
            df_compare = pd.DataFrame(comparison_data)
            print("\n" + "="*80)
            print("CHECKPOINT SUMMARY TABLE")
            print("="*80)
            print(df_compare.to_string(index=False))
            
            # Save to CSV
            df_compare.to_csv('checkpoint_comparison.csv', index=False)
            print(f"\n✅ Comparison table saved: checkpoint_comparison.csv")
    
    def generate_progress_report(self):
        """Generate complete progress report"""
        print("\n" + "="*80)
        print("📋 GENERATING PROGRESS REPORT")
        print("="*80)
        
        # Load metrics
        df = self.load_training_metrics()
        if df is None:
            return
        
        # Get key metrics at different checkpoints
        epochs = df['epoch'].values
        checkpoint_epochs = [epochs[0], epochs[len(epochs)//4], epochs[len(epochs)//2], 
                           epochs[3*len(epochs)//4], epochs[-1]]
        
        print("\n📈 KEY METRICS AT CHECKPOINTS:")
        print("-" * 80)
        
        for epoch in checkpoint_epochs:
            epoch_data = df[df['epoch'] == epoch].iloc[0]
            print(f"\nEpoch {int(epoch)}:")
            
            if 'metrics/mAP50(B)' in df.columns:
                print(f"  mAP@0.5: {epoch_data['metrics/mAP50(B)']:.4f}")
            if 'metrics/mAP50-95(B)' in df.columns:
                print(f"  mAP@0.5:0.95: {epoch_data['metrics/mAP50-95(B)']:.4f}")
            if 'metrics/precision(B)' in df.columns:
                print(f"  Precision: {epoch_data['metrics/precision(B)']:.4f}")
            if 'metrics/recall(B)' in df.columns:
                print(f"  Recall: {epoch_data['metrics/recall(B)']:.4f}")
            if 'train/box_loss' in df.columns:
                print(f"  Box Loss: {epoch_data['train/box_loss']:.4f}")
        
        # Calculate improvement
        print("\n" + "="*80)
        print("📊 OVERALL IMPROVEMENT:")
        print("-" * 80)
        
        first_epoch = df.iloc[0]
        last_epoch = df.iloc[-1]
        
        if 'metrics/mAP50(B)' in df.columns:
            map50_improvement = (last_epoch['metrics/mAP50(B)'] - first_epoch['metrics/mAP50(B)']) * 100
            print(f"mAP@0.5 Improvement: {map50_improvement:+.2f}%")
        
        if 'train/box_loss' in df.columns:
            loss_reduction = ((first_epoch['train/box_loss'] - last_epoch['train/box_loss']) / 
                             first_epoch['train/box_loss']) * 100
            print(f"Box Loss Reduction: {loss_reduction:.2f}%")
        
        print("\n" + "="*80)

def main():
    """Main function"""
    # Update this path to your training directory
    project_path = 'playing_cards_detection/training_run'
    
    if not os.path.exists(project_path):
        print(f"❌ Project path not found: {project_path}")
        print("Please update the 'project_path' variable with your actual training directory")
        return
    
    analyzer = CheckpointAnalyzer(project_path)
    
    # Generate all reports
    analyzer.compare_checkpoints()
    analyzer.plot_training_progress()
    analyzer.generate_progress_report()
    
    print("\n" + "="*80)
    print("✅ PROGRESS REPORT GENERATION COMPLETE")
    print("="*80)
    print("\nGenerated files:")
    print("  - training_progress.png")
    print("  - checkpoint_comparison.csv")

if __name__ == "__main__":
    main()
