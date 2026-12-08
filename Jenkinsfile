pipeline {
    agent any
    triggers {
        githubPush()
        pollSCM('H/2 * * * *')
    }
    environment {
        MLFLOW_TRACKING_URI = 'http://modelguard-mlflow:5000'
    }
    options { disableConcurrentBuilds() }
    stages {
        stage('Validate configuration') {
            steps {
                script {
                    if (!env.MLFLOW_TRACKING_URI?.trim()) {
                        error('Set MLFLOW_TRACKING_URI to a persistent MLflow tracking server reachable from the Docker container.')
                    }
                }
            }
        }
        stage('Build image') {
            steps { sh 'docker build -t modelguard:${BUILD_NUMBER} .' }
        }
        stage('Unit tests') {
            steps { sh 'docker run --rm modelguard:${BUILD_NUMBER} python -m pytest -q' }
        }
        stage('Train and register') {
            steps {
                sh '''mkdir -p artifacts
                    docker run --rm --network modelguard-mlops -e MLFLOW_TRACKING_URI -e GIT_COMMIT -v "$PWD/artifacts:/app/artifacts" modelguard:${BUILD_NUMBER} python -m app.train'''
            }
        }
    }
    post {
        success { archiveArtifacts artifacts: 'artifacts/fraud_model.joblib, artifacts/fraud_model.metrics.json, artifacts/fraud_model.baseline.csv', fingerprint: true }
    }
}
