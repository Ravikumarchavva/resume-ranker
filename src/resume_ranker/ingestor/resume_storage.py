import hashlib
from pathlib import Path

import boto3
from botocore.client import BaseClient
from botocore.exceptions import ClientError

from resume_ranker.configs import settings

_CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".tiff": "image/tiff",
    ".bmp": "image/bmp",
}


class MinioClient:
    def __init__(self) -> None:
        self._client: BaseClient | None = None

    def get_client(self) -> BaseClient:
        if self._client is None:
            self._client = boto3.client(
                "s3",
                endpoint_url=settings.MINIO_ENDPOINT,
                aws_access_key_id=settings.MINIO_ACCESS_KEY,
                aws_secret_access_key=settings.MINIO_SECRET_KEY,
            )
        return self._client

    def ensure_bucket(self) -> None:
        client = self.get_client()
        existing = [b["Name"] for b in client.list_buckets().get("Buckets", [])]
        if settings.MINIO_BUCKET not in existing:
            client.create_bucket(Bucket=settings.MINIO_BUCKET)

    def upload(self, data: bytes, original_name: str) -> dict:
        content_hash = hashlib.sha256(data).hexdigest()
        ext = Path(original_name).suffix.lower()
        storage_key = f"{content_hash}{ext}"
        content_type = _CONTENT_TYPES.get(ext, "application/octet-stream")

        try:
            self.get_client().head_object(Bucket=settings.MINIO_BUCKET, Key=storage_key)
            return {"storage_key": storage_key, "content_hash": content_hash, "original_name": original_name, "uploaded": False}
        except ClientError as e:
            if e.response["Error"]["Code"] != "404":
                raise

        self.get_client().put_object(
            Bucket=settings.MINIO_BUCKET,
            Key=storage_key,
            Body=data,
            ContentType=content_type,
        )
        return {"storage_key": storage_key, "content_hash": content_hash, "original_name": original_name, "uploaded": True}

    def download(self, key: str) -> bytes:
        response = self.get_client().get_object(Bucket=settings.MINIO_BUCKET, Key=key)
        return response["Body"].read()

    def delete(self, key: str) -> None:
        self.get_client().delete_object(Bucket=settings.MINIO_BUCKET, Key=key)

    def list_keys(self, prefix: str = "") -> list[str]:
        response = self.get_client().list_objects_v2(Bucket=settings.MINIO_BUCKET, Prefix=prefix)
        return [obj["Key"] for obj in response.get("Contents", [])]

    def presigned_url(self, key: str, expires_in: int = 3600) -> str:
        return self.get_client().generate_presigned_url(
            "get_object",
            Params={"Bucket": settings.MINIO_BUCKET, "Key": key},
            ExpiresIn=expires_in,
        )


minio_client = MinioClient()