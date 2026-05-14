from FM import FlowMatchingModule
import torch
from albp import ALBPInstance
from utils import process_model_output, array_to_solution

if __name__ == "__main__":
    checkpoint_path = "checkpoints/flow_matching-epoch=8202-val_loss=0.0733.ckpt"
    
    model = FlowMatchingModule.load_from_checkpoint(checkpoint_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    instance_path = "dataset/SALBP_benchmark/small data set_n=20/instance_n=20_1.alb"
    albp_instance = ALBPInstance(alb_file_path=instance_path)
    

    num_samples = 10000
    num_steps = 1000
    outputs = model.generate(
        num_samples=num_samples,
        num_steps=num_steps,
        # albp_instance=albp_instance
    )
    # print(outputs[0])

    num_success = 0
    for i in range(num_samples):
        fix_output = process_model_output(outputs[i])
        solution = array_to_solution(fix_output)
        is_valid, errors = albp_instance.check_solution(solution)
        if not is_valid:
            # print(f"Sample {i} is invalid: {errors}")
            pass
        else:
            num_success += 1
            print(f"Sample {i} is valid")
    print(f"Number of successful samples: {num_success}")
    print(f"Success rate: {num_success / num_samples}")

    