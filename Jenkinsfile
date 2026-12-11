pipeline {
    agent any
    triggers {
        githubPush()
        pollSCM('H/2 * * * *')
    }
    environment {
        MLFLOW_TRACKING_URI = 'http://modelguard-mlflow:5000'
        RELEASE_REPOSITORY = 'imt2023030/modelguard'
    }
    options { disableConcurrentBuilds() }
    parameters {
        string(name: 'AMOUNT_MULTIPLIER', defaultValue: '1.0', description: 'Synthetic amount drift multiplier for retraining')
        string(name: 'DRIFT_DETECTED_AT', defaultValue: '', description: 'Unix timestamp of drift detection (normally set by the drift job)')
        choice(name: 'MODEL_VARIANT', choices: ['standard', 'brittle', 'degraded'], description: 'standard: normal candidate. brittle: passes offline tests but mishandles new live inputs (canary must roll back). degraded: broken labels (offline gate must stop it).')
    }
    stages {
        stage('Validate configuration') {
            steps {
                script {
                    env.MG_BUILD_STARTED = "${currentBuild.startTimeInMillis / 1000}"
                    env.MG_COMMIT_TIME = sh(script: 'git show -s --format=%ct "$GIT_COMMIT"', returnStdout: true).trim()
                    env.MG_STAGE = 'validation'
                    env.MG_PROMOTED = 'false'
                    if (!env.MLFLOW_TRACKING_URI?.trim()) {
                        error('Set MLFLOW_TRACKING_URI to a persistent MLflow tracking server reachable from the Docker container.')
                    }
                }
            }
        }
        stage('Build image') {
            steps {
                script { env.MG_STAGE = 'build' }
                sh 'docker build -t modelguard:${BUILD_NUMBER} .'
            }
        }
        stage('Unit tests') {
            steps {
                script { env.MG_STAGE = 'test' }
                sh 'docker run --rm --memory=768m --memory-swap=768m modelguard:${BUILD_NUMBER} python -m pytest -q'
            }
        }
        stage('Train and register') {
            steps {
                script {
                    env.MG_STAGE = 'training'
                    env.MG_TRAIN_STARTED = sh(script: 'date +%s', returnStdout: true).trim()
                    int trained = sh(returnStatus: true, script: '''mkdir -p "artifacts/${BUILD_NUMBER}"
                        docker run --rm --memory=768m --memory-swap=768m --network modelguard-mlops -e MLFLOW_TRACKING_URI -e GIT_COMMIT -v "$PWD/artifacts/${BUILD_NUMBER}:/app/artifacts" modelguard:${BUILD_NUMBER} python -m app.train --amount-multiplier "${AMOUNT_MULTIPLIER:-1.0}" --variant "${MODEL_VARIANT:-standard}"''')
                    env.MG_TRAIN_FINISHED = sh(script: 'date +%s', returnStdout: true).trim()
                    if (trained == 3) {
                        env.MG_STOPPED_BY = 'offline-gate'
                        error('Offline model gate rejected the candidate; it was not registered or released.')
                    }
                    if (trained != 0) {
                        error("Training failed (status ${trained}).")
                    }
                }
            }
        }
        stage('Build and publish release image') {
            steps {
                script { env.MG_STAGE = 'publication' }
                withCredentials([usernamePassword(credentialsId: 'dockerhub-creds', usernameVariable: 'REGISTRY_USER', passwordVariable: 'REGISTRY_PASSWORD')]) {
                    sh '''set -eu
                        config_dir=$(mktemp -d "${WORKSPACE}/.registry-auth.XXXXXX")
                        trap 'docker --config "$config_dir" logout >/dev/null 2>&1 || true; rm -f "$config_dir/config.json"; rmdir "$config_dir" 2>/dev/null || true' EXIT
                        printf '%s' "$REGISTRY_PASSWORD" | docker --config "$config_dir" login -u "$REGISTRY_USER" --password-stdin
                        docker build -f Dockerfile.release --build-context model="artifacts/${BUILD_NUMBER}" --build-arg BASE_IMAGE="modelguard:${BUILD_NUMBER}" --build-arg GIT_SHA="$GIT_COMMIT" -t "${RELEASE_REPOSITORY}:${GIT_COMMIT}-${BUILD_NUMBER}" .
                        docker --config "$config_dir" push "${RELEASE_REPOSITORY}:${GIT_COMMIT}-${BUILD_NUMBER}"
                    '''
                }
            }
        }
        stage('Deploy candidate') {
            steps {
                script { env.MG_STAGE = 'deployment' }
                withCredentials([file(credentialsId: 'modelguard-kubeconfig', variable: 'KUBECONFIG')]) {
                    sh 'ansible-playbook -i localhost, infrastructure/ansible/deploy.yml -e "release_image=${RELEASE_REPOSITORY}:${GIT_COMMIT}-${BUILD_NUMBER}"'
                    script { env.MG_DEPLOY_STARTED = sh(script: 'date +%s', returnStdout: true).trim() }
                    script {
                        int result = sh(script: 'python3 -m app.release_wait --image "${RELEASE_REPOSITORY}:${GIT_COMMIT}-${BUILD_NUMBER}" --since "${MG_DEPLOY_STARTED}" --output "artifacts/${BUILD_NUMBER}/rollout.json"', returnStatus: true)
                        if (result != 0) {
                            env.MG_DEPLOY_OUTCOME = result == 10 ? 'failed' : 'unknown'
                            if (result == 10) { env.MG_STOPPED_BY = 'canary' }
                            error("Rollout did not complete successfully (status ${result}).")
                        }
                        env.MG_PROMOTED = 'true'
                        env.MG_DEPLOY_OUTCOME = 'promoted'
                        env.MG_STAGE = 'drift-schedule'
                    }
                    sh '''kubectl --context modelguard -n modelguard set image cronjob/modelguard-drift drift="${RELEASE_REPOSITORY}:${GIT_COMMIT}-${BUILD_NUMBER}"
                        kubectl --context modelguard -n modelguard patch cronjob modelguard-drift --type merge -p '{"spec":{"suspend":false}}'
                        kubectl --context modelguard -n modelguard set image deployment/modelguard-traffic generator="${RELEASE_REPOSITORY}:${GIT_COMMIT}-${BUILD_NUMBER}" '''
                }
            }
        }
    }
    post {
        always {
            script { env.MG_BUILD_RESULT = currentBuild.currentResult }
            sh '''mkdir -p "artifacts/${BUILD_NUMBER}"
                docker run --rm --network modelguard-mlops -e MLFLOW_TRACKING_URI -e GIT_COMMIT -e BUILD_NUMBER -e MG_BUILD_STARTED -e MG_COMMIT_TIME -e MG_DEPLOY_STARTED -e MG_TRAIN_STARTED -e MG_TRAIN_FINISHED -e MG_BUILD_RESULT -e MG_STAGE -e MG_PROMOTED -e MG_DEPLOY_OUTCOME -e MG_STOPPED_BY -e MODEL_VARIANT -e DRIFT_DETECTED_AT -e MG_RELEASE_OBSERVATION="/app/artifacts/rollout.json" -v "$PWD/app:/app/app:ro" -v "$PWD/artifacts/${BUILD_NUMBER}:/app/artifacts:ro" modelguard:mlops python -m app.delivery_metrics record || echo 'Warning: failed to record delivery metrics' '''
            archiveArtifacts artifacts: "artifacts/${env.BUILD_NUMBER}/**", allowEmptyArchive: true, fingerprint: true
        }
    }
}
