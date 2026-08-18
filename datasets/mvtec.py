import glob
import os
import random


STWAD_classes = ['gangguan']  

MVTEC2D_DIR = './datasets/STWAD' 


def load_mvtec(category, k_shot): 
    def load_phase(root_path, gt_path): 
        img_tot_paths = [] 
        gt_tot_paths = []  
        tot_labels = []   
        tot_types = []   

        gt_exists = gt_path is not None and os.path.exists(gt_path)
        if not gt_exists:
            print(f"[Info] Ground truth path not found: {gt_path}")
            print(f"[Info] Running in inference-only mode (no evaluation metrics)")

        defect_types = os.listdir(root_path) 

        for defect_type in defect_types:
            if defect_type == 'good':  
                img_paths = glob.glob(os.path.join(root_path, defect_type) + "/*.png") 
                img_tot_paths.extend(img_paths)
                gt_tot_paths.extend([0] * len(img_paths)) 
                tot_labels.extend([0] * len(img_paths))
                tot_types.extend(['good'] * len(img_paths))
            else: 
                img_paths = glob.glob(os.path.join(root_path, defect_type) + "/*.png")

                if gt_exists:
                    
                    gt_paths = [os.path.join(gt_path, defect_type, os.path.basename(s)[:-4] + '_mask.png') for s in
                                img_paths]   
                else:
                    
                    gt_paths = [0] * len(img_paths)
                img_paths.sort()
                gt_paths.sort()
                img_tot_paths.extend(img_paths)
                gt_tot_paths.extend(gt_paths)
                tot_labels.extend([1] * len(img_paths))
                tot_types.extend([defect_type] * len(img_paths))

        assert len(img_tot_paths) == len(gt_tot_paths), "Something wrong with test and ground truth pair!" 

        return img_tot_paths, gt_tot_paths, tot_labels, tot_types

    assert category in STWAD_classes
  
    test_img_path = os.path.join(MVTEC2D_DIR, category, 'test')
    train_img_path = os.path.join(MVTEC2D_DIR, category, 'train')
    ground_truth_path = os.path.join(MVTEC2D_DIR, category, 'ground_truth')

    if not os.path.exists(ground_truth_path):
        print(f"[Warning] Ground truth directory not found: {ground_truth_path}")
        ground_truth_path = None

    test_img_tot_paths, test_gt_tot_paths, test_tot_labels, \
    test_tot_types = load_phase(test_img_path, ground_truth_path)

    if os.path.exists(train_img_path):
        train_img_tot_paths, train_gt_tot_paths, train_tot_labels, \
        train_tot_types = load_phase(train_img_path, ground_truth_path)

        seed_file = os.path.join('./datasets/seeds_STWAD', category, 'selected_samples_per_run.txt')
        if os.path.exists(seed_file):
            with open(seed_file, 'r') as f:
                files = f.readlines()
            begin_str = f'#{k_shot}: '
       
            training_indx = []
            for line in files:
                if line.count(begin_str) > 0:
                    strip_line = line[len(begin_str):-1]
                    index = strip_line.split(' ')
                    training_indx = [int(item) for item in index]
            
            if training_indx:
                selected_train_img_tot_paths = [train_img_tot_paths[k] for k in training_indx]
                selected_train_gt_tot_paths = [train_gt_tot_paths[k] for k in training_indx]
                selected_train_tot_labels = [train_tot_labels[k] for k in training_indx]
                selected_train_tot_types = [train_tot_types[k] for k in training_indx]
            else:
                
                selected_train_img_tot_paths = train_img_tot_paths
                selected_train_gt_tot_paths = train_gt_tot_paths
                selected_train_tot_labels = train_tot_labels
                selected_train_tot_types = train_tot_types
        else:
            
            selected_train_img_tot_paths = train_img_tot_paths
            selected_train_gt_tot_paths = train_gt_tot_paths
            selected_train_tot_labels = train_tot_labels
            selected_train_tot_types = train_tot_types
    else:
       
        print(f"[Warning] Train directory not found: {train_img_path}")
        print(f"[Info] Running in test-only mode (inference without training data)")
        selected_train_img_tot_paths = []
        selected_train_gt_tot_paths = []
        selected_train_tot_labels = []
        selected_train_tot_types = []

    return (selected_train_img_tot_paths, selected_train_gt_tot_paths, selected_train_tot_labels, selected_train_tot_types), \
           (test_img_tot_paths, test_gt_tot_paths, test_tot_labels, test_tot_types)  
