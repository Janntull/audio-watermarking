conda create -n audio_wm_312 python=3.12
conda activate audio_wm_312
pip install torch_optimizer

first is argument code.
How to run the code?
python main.py --mode train --data_dir prepared_data --batch_size 8 --max_epochs 20000 --learning_rate 1e-10 --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-25_15-22-16/checkpoints/final_model.ckpt

1. when checkpoint load like this and if no load it run with default.
2. Lambda 1 and 2 and scaling factor added

Run:
python script_name.py --data_dir /path/to/data --lambda1 0.5 --lambda2 2.0 --scaling_factor 1.5 --optimizer radam
python main.py --mode train --data_dir prepared_data --batch_size 16 --max_epochs 500 --learning_rate 1e-6  --lambda1 10 --lambda2 1 --scaling_factor 10 --optimizer radam

1. PSNR calculation process is amplitude based



241126

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-8  --lambda1 1e-10 --lambda2 100 --scaling_factor 1 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-26_18-17-03/checkpoints/best_model.ckpt



---------------------

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-3  --lambda1 1000 --lambda2 0.01 --scaling_factor 1 --optimizer radam *********************

_________________

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --learning_rate 1e-4 --lambda1 0.001 --lambda2 10 --scaling_factor 1 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-26_18-52-18/checkpoints/best_model.ckpt


_____________27 November 2024______________________________

 python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 2000 --learning_rate 1e-4 --lambda1 0.001 --lambda2 100 --scaling_factor 0.8 --optimizer radam --checkpoint_path/home/iclab/Moon/Moon2/results/2024-11-26_19-21-08/checkpoints/best_model.ckpt

 python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-3  --lambda1 1000 --lambda2 0.1 --scaling_factor 1 --optimizer radam (good value)

  python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --learning_rate 1e-3  --lambda1 0.1 --lambda2 100 --scaling_factor 0.8 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-27_14-15-12/checkpoints/best_model.ckpt  ***********

  python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --learning_rate 1e-4  --lambda1 0.001 --lambda2 5000 --scaling_factor 0.5 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-27_14-15-12/checkpoints/best_model.ckpt


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --learning_rate 1e-4  --lambda1 0.001 --lambda2 100 --scaling_factor 0.3 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-27_14-15-12/checkpoints/best_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 600 --learning_rate 1e-4  --lambda1 0.001 --lambda2 1000 --scaling_factor 0.8 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-27_14-15-12/checkpoints/best_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --learning_rate 1e-3 --lambda1 1e-6 --lambda2 1000 --scaling_factor 0.5 --optimizer adamW --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-27_14-15-12/checkpoints/best_model.ckpt


________________28 November 2024 _______________________

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-3 --lambda1 1e-10 --lambda2 10000 --scaling_factor 0.5 --optimizer radam

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --learning_rate 1e-3 --lambda1 1e-100 --lambda2 50000 --scaling_factor 0.05 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-28_16-22-00/checkpoints/best_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --learning_rate 1e-3 --lambda1 1e-100 --lambda2 100000 --scaling_factor 0.05 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-28_15-55-58/checkpoints/best_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 100 --learning_rate 1e-4
 ==Add defaulr lambda1 = 1 and lambda2 = 10
 == Remove the argument code for lambda optimizer and scaling factor


 python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-4 --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-28_16-43-05/checkpoints/best_model.ckpt ************************* (PSNR)


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-3  --lambda1 1000 --lambda2 0.001 --scaling_factor 1 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/results/2024-11-28_16-52-16/checkpoints/best_model.ckpt



python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 300 --learning_rate 1e-4 --optimizer radam

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 300 --learning_rate 1e-3  --lambda1 1000 --lambda2 0.001 --scaling_factor 1 --optimizer radam 


______________ 29 November 2024 _______________________
 
python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 100 --learning_rate 1e-5 --optimizer radam

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1500 --learning_rate 1e-4 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/result/2024-11-29_14-22-11/checkpoints/best_model.ckpt
__________________________________________________________________________________________________________________________

L1 = 0.001 L2 = 1000 SF = 0.8
python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 100 --learning_rate 1e-5 --optimizer radam

L1 = 10 L2 = 1000 SF = 0.2
python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 200 --learning_rate 1e-5 --optimizer radam --checkpoint_path /home/iclab/Moon/Moon2/result1/2024-11-29_21-38-10/checkpoints/best_model.ckpt


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-5


________________________________________2/12/2024 _____________________________________

##### python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_12-04-39/checkpoints/best_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt

_____________________________________ 3/12/2024 _____________________________________________________

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt


######   python main.py --mode train --data_dir prepared_data2 --batch_size 32 --max_epochs 500 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt

__________________________________ 4/12/2024 _____________________________________________

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt

######### 11 december 2024 #############################################

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 200 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt --attack_type lowpass --attack_params '{"cutoff": 4000}'
python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 200 --learning_rate 1e-3 /--checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt 

----------------------------------12/12/2024 -------------------------------------------------------


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 200 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 200 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt --attack_type lowpass --attack_params '{"cutoff": 2000}'

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 55 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt 

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 55 --learning_rate 1e-3 --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt --attack_type lowpass_filter --attack_params '{"cutoff_freq": 3000}'


_______________________________________16/12/2024_______________________________________________________________
Before attack : python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --learning_rate 1e-3  --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt 

                python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt 


After Attack :    python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt --attacks lowpass highpass white_noise crop resample 

                python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt --attacks lowpass


__________________________17/12/2024_______________________________________________________________

                python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 50 --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt 

 python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 5 --attack_type low_pass_filter


 ________________________________18/12/2024__________________________________________________________________

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 100 --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt --attack_type low_pass_filter

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 150 --checkpoint_path /home/iclab/Moon/Moon2/Before_Attack_result/2024-12-18_11-48-47/checkpoints/best_model.ckpt --attack_type low_pass_filter

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 150 --checkpoint_path /home/iclab/Moon/Moon2/Before_Attack_result/2024-12-18_11-48-47/checkpoints/best_model.ckpt --attack_type low_pass_filter



_______________________________26/12/2024___________________________________________________________________________

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 150 --attack_type low_pass_filter

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 200 --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-02_11-50-59/checkpoints/best_model.ckpt --attack_type low_pass_filter

/home/iclab/Moon/Moon2/result2/2024-12-03_16-35-15


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 300 --checkpoint_path /home/iclab/Moon/Moon2/result2/2024-12-03_16-35-15/checkpoints/best_model.ckpt --attack_type low_pass_filter



python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 150

-----------------------------27/12/2024-----------------------------------------------------------------------------------

Best checkpoint:      /home/iclab/Moon/Moon2/Before_Attack_result/2024-12-27_14-45-06/checkpoints/final_model.ckpt ...........

Train model::::::: 
--------------------------------------------------
python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 400 --checkpoint_path /home/iclab/Moon/Moon2/Before_Attack_result/2024-12-27_14-45-06/checkpoints/final_model.ckpt 

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 350 --checkpoint_path /home/iclab/Moon/Moon2/Before_Attack_result/2024-12-27_14-45-06/checkpoints/final_model.ckpt --attack_type low_pass_filter


python main_sh.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --checkpoint_path /home/iclab/Moon/Moon2/Before_Attack_result/2024-12-27_14-45-06/checkpoints/final_model.ckpt



## python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 10

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 2000 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/best_checkpoints/2024-12-27_14-45-06/checkpoints/final_model.ckpt

##########################

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 3000 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/best_checkpoints/2024-12-27_14-45-06/checkpoints/final_model.ckpt


02/02/2025 #########################################################

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1500 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_1/2025-02-03_11-21-44/checkpoints/final_model.ckpt


1. python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1500 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result1/2025-02-03_15-24-38/checkpoints/final_model.ckpt
2. python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1500 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result1/2025-02-03_15-40-24/checkpoints/final_model.ckpt
3. python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1500 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result1/2025-02-03_15-53-00/checkpoints/final_model.ckpt
4. python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1800 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result1/2025-02-03_16-06-43/checkpoints/final_model.ckpt
5. python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1800 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result1/2025-02-03_17-44-06/checkpoints/final_model.ckpt
6. python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1600 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result1/2025-02-03_17-44-06/checkpoints/final_model.ckpt
7. python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1600 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result1/2025-02-03_17-44-06/checkpoints/final_model.ckpt  (ber base early stopping)


03/02/2025###############################################

1. python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 100
2. python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 400 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/best_checkpoints/2024-12-27_14-45-06/checkpoints/final_model.ckpt


3. python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 400 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result2/2025-02-04_19-07-35/checkpoints/final_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_19-54-12/checkpoints/final_model.ckpt


a. /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_19-44-21/checkpoints/final_model.ckpt


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_19-59-17/checkpoints/final_model.ckpt


python main.py --mode train --data_dir prepared_data --batch_size 64 --max_epochs 500 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_20-05-44/checkpoints/final_model.ckpt


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_20-10-28/checkpoints/final_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_20-18-11/checkpoints/final_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_20-25-46/checkpoints/final_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_20-29-31/checkpoints/final_model.ckpt ((optimizer = RAdam(self.parameters(), lr=3e-4, weight_decay=1e-4)  ))


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_20-51-54/checkpoints/final_model.ckpt ((optimizer = RAdam(self.parameters(), lr=3e-4, weight_decay=1e-5)  
))


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_20-58-16/checkpoints/final_model.ckpt (( optimizer = RAdam(self.parameters(), lr=2e-4, weight_decay=1e-5)  ))



python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_21-01-38/checkpoints/final_model.ckpt


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_21-06-26/checkpoints/final_model.ckpt


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1200 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_21-15-27/checkpoints/final_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1200 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_21-23-04/checkpoints/final_model.ckpt   (scaling factor = 2)


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1500 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/final_result3/2025-02-04_21-38-09/checkpoints/final_model.ckpt



################### Start from beginning ###################################

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 100  (l1=100; l2=0.1; sc=1.5; lr=1e-4)

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 300  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/F1/2025-02-05_14-09-04/checkpoints/final_model.ckpt (l1=1000; l2=1; sc=1.5; lr=1e-5)

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/best_checkpoints/2024-12-27_14-45-06/checkpoints/final_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/F2/2025-02-05_17-21-59/checkpoints/final_model.ckpt


######################  start again #############################################################

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/best_checkpoints/2024-12-27_14-45-06/checkpoints/final_model.ckpt


python main.py --mode train --data_dir prepared_data --batch_size 16 --max_epochs 500  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/F2/2025-02-06_20-04-27/checkpoints/final_model.ckpt


##############################################################################################################

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/best_checkpoints/2024-12-27_14-45-06/checkpoints/final_model.ckpt


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 2000  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/F3/2025-02-08_15-32-27/checkpoints/final_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 3000  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/F3/2025-02-10_15-23-54/checkpoints/final_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 3000  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/F3/2025-02-10_18-31-13/checkpoints/final_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 3500  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/F3/2025-02-10_19-18-37/checkpoints/final_model.ckpt




python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 3500  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/best_checkpoints/2024-12-27_14-45-06/checkpoints/final_model.ckpt


python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 3500  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/F4/2025-02-11_13-53-32/checkpoints/final_model.ckpt



#################################################################################################################

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 300  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/F10/2025-02-18_15-00-03/checkpoints/final_model.ckpt



==========================================================================================================================================================================================================================================================================

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 300  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/F3/2025-02-22_15-09-26/checkpoints/final_model.ckpt



====================================================================================================================================================================================================================================================================

After apply guided attack and attack simulations:::::::::::::::::

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 5000  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/Result2/2025-03-05_16-55-49/checkpoints/final_model.ckpt

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 5000  --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/Result3/2025-03-07_13-17-41/checkpoints/final_model.ckpt *********************


# First step to getting 40dB PSNR before apply attack
python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 500 

python main.py --mode train --data_dir prepared_data --batch_size 32 --max_epochs 1000 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/Result3/2025-03-08_13-02-53/checkpoints/final_model.ckpt


new model:

lambda 1 = 1
lambda 2 = 1000
Scaling factor = 1

python main.py --mode train --data_dir prepared_dataset --batch_size 32 --max_epochs 1000 

BER :
(attack evaluation):::
python main.py --mode train --data_dir prepared_dataset --batch_size 32 --max_epochs 1500 --checkpoint_path /home/iclab/Moon/Audio_WM_DL_moon/x_my_project/Rr1/2025-04-04_11-58-46/checkpoints/final_model.ckpt