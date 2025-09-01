import torch
import argparse

def test_reward_reshaping_and_masking():
    # Setup test parameters
    args = argparse.Namespace()
    args.n_samples_per_prompt = 2
    gc_epsilon = 0.1
    
    # Create sample rewards
    # Shape: [batch_size, sequence_length]
    # For simplicity, we'll use batch_size=2, sequence_length=3*n_samples_per_prompt=6
    aux_reward = torch.tensor([
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
        [0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
    ])
    acc_reward = torch.tensor([
        [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],  # a_avg > b_avg + epsilon
        [0.5, 0.6, 0.3, 0.4, 0.7, 0.8],   # b_avg > a_avg + epsilon
        [0.7, 0.8, 0.7, 0.9, 1.1, 1.2], # else
    ])
    fmt_reward = torch.tensor([
        [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    ])
    
    # Reshape rewards to [batch_size, 3, n_samples_per_prompt]
    aux_reward = aux_reward.reshape(-1, 3, args.n_samples_per_prompt)
    acc_reward = acc_reward.reshape(-1, 3, args.n_samples_per_prompt)
    fmt_reward = fmt_reward.reshape(-1, 3, args.n_samples_per_prompt)
    
    print("Reshaped aux_reward:", aux_reward)
    print("Reshaped acc_reward:", acc_reward)
    print("Reshaped fmt_reward:", fmt_reward)
    
    # Extract main rewards (index 2)
    main_aux_reward = aux_reward[:, 2, :]
    main_acc_reward = acc_reward[:, 2, :]
    main_fmt_reward = fmt_reward[:, 2, :]
    
    print("\nMain aux reward:", main_aux_reward)
    print("Main acc reward:", main_acc_reward)
    print("Main fmt reward:", main_fmt_reward)
    
    # Calculate averages for comparison
    a_avg = acc_reward[:, 0, :].mean(-1, keepdim=True)
    b_avg = acc_reward[:, 1, :].mean(-1, keepdim=True)
    
    print("\na_avg:", a_avg)
    print("b_avg:", b_avg)
    print("a_avg >= b_avg + epsilon:", a_avg >= b_avg + gc_epsilon)
    print("b_avg >= a_avg + epsilon:", b_avg >= a_avg + gc_epsilon)
    
    # Apply masking logic
    main_aux_reward_mask = torch.zeros_like(main_aux_reward)
    # main_aux_reward_mask = torch.where(
    #     a_avg >= b_avg + gc_epsilon, 
    #     torch.ones_like(main_aux_reward), 
    #     torch.where(
    #         b_avg >= a_avg + gc_epsilon, 
    #         -torch.ones_like(main_aux_reward), 
    #         torch.zeros_like(main_aux_reward)
    #     )
    # )
    main_aux_reward_mask = torch.where(a_avg >= b_avg + gc_epsilon, torch.ones_like(main_aux_reward), torch.where(b_avg >= a_avg + gc_epsilon, -torch.ones_like(main_aux_reward), torch.zeros_like(main_aux_reward)))
    
    print("\nMask:", main_aux_reward_mask)
    
    # Apply mask to main_aux_reward
    masked_main_aux_reward = main_aux_reward * main_aux_reward_mask
    
    print("\nMasked main aux reward:", masked_main_aux_reward)
    
    # Verify expected results
    # For the first prompt: a_avg > b_avg + epsilon, so mask should be 1
    # For the second prompt: b_avg > a_avg + epsilon, so mask should be -1
    expected_mask = torch.tensor([
        [-1.0, -1.0],
        [1.0, 1.0],
        [0.0, 0.0],
    ])
    
    # expected_masked_reward = torch.tensor([
    #     [0.5, 0.6],
    #     [-0.9, -1.0]
    # ])
    
    print("\nMask correct:", torch.allclose(main_aux_reward_mask, expected_mask))
    # print("Masked reward correct:", torch.allclose(masked_main_aux_reward, expected_masked_reward))

if __name__ == "__main__":
    test_reward_reshaping_and_masking()