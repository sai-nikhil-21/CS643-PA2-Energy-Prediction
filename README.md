# CS 643 Cloud Computing | Programming Assignment 2

## Energy Consumption Prediction using Spark MLlib and AWS EC2

**Student:** Sai Nikhil Aluri  
**Semester:** Fall 2026  
**Language:** Python / PySpark

## Submission links

- [GitHub source code](https://github.com/sai-nikhil-21/CS643-PA2-Energy-Prediction)
- [Docker Hub image](https://hub.docker.com/r/sainikhild/cs643-energy-predictor) (`sainikhild/cs643-energy-predictor:v1`)

## Quick start for the TA

On a Linux host with Docker installed, place the instructor's `TestDataset.csv` in the current directory:

```bash
sudo docker pull sainikhild/cs643-energy-predictor:v1
sudo docker run --rm \
  -v "$PWD:/data:ro" \
  sainikhild/cs643-energy-predictor:v1 /data/TestDataset.csv
```

The image includes the saved model and the required software. It prints the RMSE and the first 10 actual and predicted values. The validation RMSE I obtained was **0.013731**. The test dataset used for grading was not available to me.

## 1. Overview

For this assignment, I used Spark MLlib on four Ubuntu EC2 instances to predict energy consumption. I trained Linear Regression, Random Forest and Gradient Boosted Trees using `TrainingDataset.csv` and compared their RMSE using `ValidationDataset.csv`. I saved the model with the lowest RMSE and used it for prediction on one EC2 instance, both with and without Docker.

```mermaid
flowchart TD
    T[Training CSV] --> S[Spark driver and master]
    V[Validation CSV] --> S
    S --> W0[Master host worker]
    S --> W1[Worker 1]
    S --> W2[Worker 2]
    S --> W3[Worker 3]
    W0 --> M[Best pipeline on shared NFS]
    W1 --> M
    W2 --> M
    W3 --> M
    M --> P[Single EC2 prediction]
    M --> D[Docker prediction]
    F[Local test CSV] --> P
    F --> D
    P --> R[RMSE]
    D --> R
```

## 2. Files and requirements

| File | Purpose |
| --- | --- |
| `training/train_model.py` | Distributed model fitting, validation and saving |
| `prediction/predict.py` | Model loading, CSV prediction and RMSE |
| `data/TrainingDataset.csv` | 800 training records |
| `data/ValidationDataset.csv` | 200 validation records |
| `model/energy_model/` | Saved Linear Regression pipeline, including preprocessing |
| `Dockerfile`, `.dockerignore` | Prediction image build |
| `images/` | Implementation and execution evidence |

Software versions I used: Ubuntu 26.04.1 LTS, Java 17, Spark 3.5.3, Python 3.11.18, NumPy 1.26.4 and Docker Engine 29.1.3. The training project path is `/home/ubuntu/CS643_PA2`.

The input features are building type, square footage, number of occupants, appliances used, average temperature and day of week. The target column is `Energy Consumption`. Use the original CSV headers and download the datasets from Canvas if needed.

## 3. Set up the AWS environment

1. Start AWS Academy Learner Lab and open the AWS console in `us-east-1` (N. Virginia).
2. Launch four Ubuntu EC2 instances (`t3.medium` in this setup, approximately 20 GiB root storage each), using the same VPC/subnet and an SSH key pair.
3. Assign public IPv4 addresses for SSH and allow outbound connectivity for dependency installation.
4. Use the same security group on all instances: inbound SSH (TCP 22) from My IP and an all-traffic inbound rule referencing that same security group for Spark and NFS communication. Do not expose internal service ports publicly.
5. Wait until all four instances are running and pass status checks.

| Instance | Private IP used in the lab | Role |
| --- | --- | --- |
| spark-master | 172.31.28.122 | Master, driver, worker (1 core) |
| spark-worker1 | 172.31.17.165 | Worker (2 cores) |
| spark-worker2 | 172.31.25.212 | Worker (2 cores) |
| spark-worker3 | 172.31.25.190 | Worker (2 cores) |

From Windows PowerShell, open one SSH session per instance. Replace `PUBLIC_IP` with each instance's current public IP and use the correct private key path:

```powershell
ssh -i "$HOME\Downloads\cs643-pa2-key.pem" ubuntu@PUBLIC_IP
```

Run the remaining Bash commands in the Ubuntu SSH sessions. Replace the private IPs shown here with the IPs of your own instances.

Evidence: [four SSH sessions](images/01_ec2_ssh_four_nodes.png).

## 4. Install Java, Python and Spark

Run these commands on **all four EC2 instances**:

```bash
sudo apt-get update
sudo apt-get install -y openjdk-17-jdk curl wget git
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.11
uv venv --python 3.11 "$HOME/spark-venv"
uv pip install --python "$HOME/spark-venv/bin/python" numpy==1.26.4

cd /tmp
wget https://archive.apache.org/dist/spark/spark-3.5.3/spark-3.5.3-bin-hadoop3.tgz
tar -xzf spark-3.5.3-bin-hadoop3.tgz
sudo mv spark-3.5.3-bin-hadoop3 /opt/spark
sudo chown -R ubuntu:ubuntu /opt/spark

java -version
"$HOME/spark-venv/bin/python" --version
/opt/spark/bin/spark-submit --version
```

I initially had a serialization error with Python 3.14. I installed Python 3.11 in a separate environment on all four instances to fix it.

Evidence: [Spark installation](images/02_spark_installation_four_nodes.png), [initial Python error](images/05_python_314_serialization_error.png).

## 5. Configure the Spark cluster

On the **master**, create the Spark environment configuration and start both the master and its local worker:

```bash
cat > /opt/spark/conf/spark-env.sh <<'CONFIG'
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export SPARK_MASTER_HOST=172.31.28.122
export SPARK_MASTER_PORT=7077
export SPARK_MASTER_WEBUI_PORT=8080
export SPARK_WORKER_CORES=1
export SPARK_WORKER_MEMORY=1g
export PYSPARK_PYTHON=/home/ubuntu/spark-venv/bin/python
export PYSPARK_DRIVER_PYTHON=/home/ubuntu/spark-venv/bin/python
CONFIG
/opt/spark/sbin/start-master.sh
/opt/spark/sbin/start-worker.sh spark://172.31.28.122:7077
jps
```

On **each dedicated worker**, run:

```bash
cat > /opt/spark/conf/spark-env.sh <<'CONFIG'
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export SPARK_WORKER_CORES=2
export SPARK_WORKER_MEMORY=2g
export PYSPARK_PYTHON=/home/ubuntu/spark-venv/bin/python
export PYSPARK_DRIVER_PYTHON=/home/ubuntu/spark-venv/bin/python
CONFIG
/opt/spark/sbin/start-worker.sh spark://172.31.28.122:7077
jps
```

If services are already running, stop the workers with `/opt/spark/sbin/stop-worker.sh` and, if changing master configuration, stop the master with `/opt/spark/sbin/stop-master.sh` before restarting. The master should show `Master` and `Worker`, and each dedicated host should show `Worker`.

Open a separate local PowerShell terminal to access the Spark dashboard:

```powershell
ssh -i "$HOME\Downloads\cs643-pa2-key.pem" -N -L 8080:localhost:8080 ubuntu@MASTER_PUBLIC_IP
```

Open `http://localhost:8080` and check that four workers are alive with seven cores in total. My final dashboard showed 7.7 GiB of worker memory. The settings above allocate 7 GiB, enough for the seven executors used in training.

Evidence: [initial processes](images/03_spark_initial_master_worker_processes.png), [corrected Python configuration](images/06_python_311_worker_restart_nfs_exports.png), [four-worker dashboard](images/04_spark_dashboard_four_alive_workers.png). The initial screenshots were taken before I fixed the Python version.

## 6. Prepare the project and shared storage

On the **master**, clone the source repository and prepare the directories:

```bash
cd /home/ubuntu
git clone https://github.com/sai-nikhil-21/CS643-PA2-Energy-Prediction.git CS643_PA2
cd ~/CS643_PA2
mkdir -p data shared/data logs/events model
```

If the project already exists, use that directory. If the CSV files are missing, download them from Canvas and copy them from PowerShell:

```powershell
scp -i "$HOME\Downloads\cs643-pa2-key.pem" "$HOME\Downloads\CS643_PA2_Final\data\TrainingDataset.csv" ubuntu@MASTER_PUBLIC_IP:/home/ubuntu/CS643_PA2/data/
scp -i "$HOME\Downloads\cs643-pa2-key.pem" "$HOME\Downloads\CS643_PA2_Final\data\ValidationDataset.csv" ubuntu@MASTER_PUBLIC_IP:/home/ubuntu/CS643_PA2/data/
```

I used NFS so that all four instances could access the same directory when Spark saves the model. Run on the **master**:

```bash
cd ~/CS643_PA2
sudo apt-get install -y nfs-kernel-server
cp data/TrainingDataset.csv data/ValidationDataset.csv shared/data/
sudo mkdir -p /etc/exports.d
echo '/home/ubuntu/CS643_PA2/shared 172.31.17.165(rw,sync,no_subtree_check) 172.31.25.212(rw,sync,no_subtree_check) 172.31.25.190(rw,sync,no_subtree_check)' | sudo tee /etc/exports.d/cs643.exports
sudo systemctl enable --now nfs-kernel-server
sudo exportfs -rav
sudo exportfs -v
```

On **each of the three dedicated workers**:

```bash
sudo apt-get update
sudo apt-get install -y nfs-common
mkdir -p ~/CS643_PA2/shared
if ! mountpoint -q ~/CS643_PA2/shared; then
    sudo mount -t nfs 172.31.28.122:/home/ubuntu/CS643_PA2/shared /home/ubuntu/CS643_PA2/shared
fi
mountpoint ~/CS643_PA2/shared
ls -lh ~/CS643_PA2/shared/data/
touch ~/CS643_PA2/shared/$(hostname).test
```

On the master, run `ls -l ~/CS643_PA2/shared/*.test` to check that each worker can write to the shared directory. Remount it after restarting the instances if needed. The driver reads the CSV files from `data/`, and Spark distributes the records to the workers. NFS is used for saving the model.

## 7. Parallel model training (50 points)

The training script splits the datasets into 16 partitions and caches them. I used `StringIndexer` and `OneHotEncoder` for the categorical columns and `VectorAssembler` to combine the features without including the target column. All three models are fitted on the training data and compared using validation RMSE.

Run on the **master**:

```bash
cd ~/CS643_PA2
mkdir -p logs/events
set -o pipefail
/opt/spark/bin/spark-submit \
  --master spark://172.31.28.122:7077 \
  --deploy-mode client \
  --driver-memory 1g \
  --executor-memory 1g \
  --executor-cores 1 \
  --total-executor-cores 7 \
  --conf spark.driver.host=172.31.28.122 \
  --conf spark.pyspark.python=/home/ubuntu/spark-venv/bin/python \
  --conf spark.pyspark.driver.python=/home/ubuntu/spark-venv/bin/python \
  --conf spark.sql.shuffle.partitions=28 \
  --conf spark.default.parallelism=28 \
  --conf spark.eventLog.enabled=true \
  --conf spark.eventLog.dir=file:///home/ubuntu/CS643_PA2/logs/events \
  training/train_model.py 2>&1 | tee logs/training.log
```

### Final training results (November 29, 2026)

| Model | Parameters | Validation RMSE |
| --- | --- | ---: |
| Linear Regression | `maxIter=100`, `regParam=0.0` | **0.013731** |
| Random Forest | `numTrees=50`, `maxDepth=5`, `seed=42` | 302.552231 |
| Gradient Boosted Trees | `maxIter=50`, `maxDepth=4`, `seed=42` | 206.866175 |

I selected Linear Regression because it had the lowest validation RMSE. The pipeline was saved to `/home/ubuntu/CS643_PA2/shared/energy_model`.

![Distributed training running on four EC2 hosts](images/13_final_distributed_training_running.png)

![Final training results and model save](images/15_final_training_results.png)

### Distributed execution verification

I checked the Spark event log for application `app-20261129210431-0000` to see whether the workers were actually running tasks. The log recorded seven executors and 9,436 successful tasks:

| Host | Successful tasks |
| --- | ---: |
| Master (172.31.28.122) | 3,307 |
| Worker 1 (172.31.17.165) | 2,082 |
| Worker 2 (172.31.25.212) | 2,082 |
| Worker 3 (172.31.25.190) | 1,965 |
| **Total** | **9,436** |

The task count covers the entire application, including preprocessing, training and evaluation. Linear Regression stages 16 and 17 (`WeightedLeastSquares`) and tree training stages 29, 30 and 32 ran on all four hosts. This confirmed that the workers were used for model training.

![Spark task and ML stage evidence](images/18_distributed_task_execution_verification.png)

Earlier run and NFS checks: [training and shared storage evidence](images/07_distributed_training_rmse_nfs_verification.png).

## 8. Prediction on one EC2 instance without Docker (20 points)

For prediction, I reused the master EC2 instance without using the other workers. The prediction script uses `local[2]`, takes a CSV file path as an argument and calculates RMSE using MLlib's `RegressionEvaluator`.

On the **master**, verify the newly trained pipeline:

```bash
cd ~/CS643_PA2
/opt/spark/bin/spark-submit \
  --master 'local[2]' --driver-memory 1g \
  --conf spark.pyspark.python=/home/ubuntu/spark-venv/bin/python \
  --conf spark.pyspark.driver.python=/home/ubuntu/spark-venv/bin/python \
  prediction/predict.py data/ValidationDataset.csv \
  --model /home/ubuntu/CS643_PA2/shared/energy_model
```

After checking the new model, back up the previous model and copy the saved pipeline into the project:

```bash
if [ -d model/energy_model ]; then
    mv model/energy_model "model/energy_model_backup_$(date +%s)"
fi
cp -a shared/energy_model model/energy_model
```

To use the model already in the repository, install the software from Section 4 on one Ubuntu EC2 instance, clone the repository and run the following from its root. Spark workers and NFS are not required.

```bash
/opt/spark/bin/spark-submit \
  --master 'local[2]' --driver-memory 1g \
  --conf spark.pyspark.python=/home/ubuntu/spark-venv/bin/python \
  --conf spark.pyspark.driver.python=/home/ubuntu/spark-venv/bin/python \
  prediction/predict.py data/ValidationDataset.csv
```

Replace `data/ValidationDataset.csv` with the actual path to `TestDataset.csv` for grading. The CSV must have the same feature columns and the `Energy Consumption` label.

![Successful single-instance prediction](images/08_single_instance_prediction_success.png)

## 9. Docker prediction (20 points)

I packaged the prediction script and saved model with Python 3.11, Java 17, PySpark 3.5.3, NumPy 1.26.4 and `procps`. The CSV file is passed to the container through a volume mount.

### Build on one EC2 instance

On the master, install Docker if it is not already available, then build from the project root using the packaged model:

```bash
sudo apt-get update
sudo apt-get install -y docker.io
sudo systemctl enable --now docker
cd ~/CS643_PA2
sudo docker build -t cs643-energy-predictor:v1 .
```

I published the image to Docker Hub using the following commands. Use your own repository and access token if building and publishing a new image:

```bash
sudo docker login -u sainikhild
sudo docker tag cs643-energy-predictor:v1 sainikhild/cs643-energy-predictor:v1
sudo docker push sainikhild/cs643-energy-predictor:v1
sudo docker tag cs643-energy-predictor:v1 sainikhild/cs643-energy-predictor:latest
sudo docker push sainikhild/cs643-energy-predictor:latest
sudo docker logout
```

Evidence: [image push](images/09_docker_hub_image_push_success.png), [published tags](images/10_docker_hub_published_tags.png).

### Pull and run the published image

From the project root on an EC2 host with Docker:

```bash
sudo docker pull sainikhild/cs643-energy-predictor:v1
sudo docker run --rm \
  --network none \
  --hostname cs643-predictor \
  --add-host cs643-predictor:127.0.0.1 \
  -v "$PWD/data:/data:ro" \
  sainikhild/cs643-energy-predictor:v1 /data/ValidationDataset.csv
echo "DOCKER_EXIT_CODE=$?"
```

I ran the container with `--network none` to check that it could predict without connecting to the Spark cluster. For `TestDataset.csv`, use the command at the beginning of this README.

![Final Docker prediction and exit code](images/17_final_published_docker_prediction.png)

### Published image version

The image uses `linux/amd64`. Both `v1` and `latest` pointed to the same image when I checked them. To pull that exact version, use its digest:

```bash
sudo docker pull sainikhild/cs643-energy-predictor@sha256:0137cd5a0c80ceaa9587756a5441ad99419919a8cc7d035485fc64b2ca07a62c
```

![Docker repository digest and platform](images/19_docker_image_digest_verification.png)

## 10. Results and implementation notes

| Verification | Observed result |
| --- | --- |
| Distributed training | 4 EC2 hosts, 7 executor cores |
| Training / validation records | 800 / 200 |
| Best model | Linear Regression |
| Distributed validation RMSE | 0.013731 |
| Single-instance prediction RMSE | 0.013731 |
| Docker prediction RMSE | 0.013731 |
| Final Docker exit code | 0 |

All RMSE values above are from the provided validation dataset. I did not have the hidden test dataset.

During the project I had issues with Python compatibility, saving the model and Docker warnings. I fixed them by using Python 3.11, mounting an NFS shared directory and adding `procps` and the local hostname configuration. In the last training run, Spark also reported a Cholesky solver warning and completed training using the Quasi-Newton solver.

## 11. AI tools used and experience (10 points)

**Code generated using AI:** I used ChatGPT to help generate the training and prediction scripts, MLlib pipelines, RMSE calculation, Dockerfile, `.dockerignore`, setup commands and README. I also used Cursor while working with the project files and Git.

**Code adapted from AI output:** I made changes with AI guidance after testing the initial code. These included saving the model in the NFS directory, setting Python 3.11 for the Spark driver and workers, and adding `procps` to the Dockerfile.

**Code written from scratch:** I did not write a separate application module completely from scratch. I worked on the EC2 and Spark setup, ran and debugged the code, checked the results and published the project.

**Overall experience:** ChatGPT helped me get started with Spark and Docker and understand the errors I encountered. The initial code did not work completely in my EC2 environment because of the Python version and model saving issues. I had to make changes and test again with AI guidance. Checking the Spark logs helped me understand how work was distributed among the four instances. I also learned how to package a model in Docker and use it without the training cluster. Both prediction methods gave the same RMSE.


## References

- [Apache Spark 3.5.3 documentation](https://spark.apache.org/docs/3.5.3/)
- [Spark standalone mode](https://spark.apache.org/docs/3.5.3/spark-standalone.html)
- [Spark ML pipelines](https://spark.apache.org/docs/3.5.3/ml-pipeline.html)
- [Docker bind mounts](https://docs.docker.com/engine/storage/bind-mounts/)
