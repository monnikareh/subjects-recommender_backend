podman login --authfile ~/.config/containers/auth.json cerit.io
podman build -t cerit.io/xrehako1/recommender-api-image .
podman push cerit.io/xrehako1/recommender-api-image:latest
kubectl rollout restart deployment recommender-api -n rehakova-ns
