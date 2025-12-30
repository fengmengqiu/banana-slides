"""Settings model"""
from datetime import datetime, timezone
from . import db


class Settings(db.Model):
    """
    Settings model - stores global application settings
    """
    __tablename__ = 'settings'

    id = db.Column(db.Integer, primary_key=True, default=1)
    ai_provider_format = db.Column(db.String(20), nullable=False, default='gemini')  # AI提供商格式: openai, gemini
    api_base_url = db.Column(db.String(500), nullable=True)  # API基础URL
    api_key = db.Column(db.String(500), nullable=True)  # API密钥
    image_resolution = db.Column(db.String(20), nullable=False, default='2K')  # 图像清晰度: 1K, 2K, 4K
    image_aspect_ratio = db.Column(db.String(10), nullable=False, default='16:9')  # 图像比例: 16:9, 4:3, 1:1
    max_description_workers = db.Column(db.Integer, nullable=False, default=5)  # 描述生成最大工作线程数
    max_image_workers = db.Column(db.Integer, nullable=False, default=8)  # 图像生成最大工作线程数

    # 新增：大模型与 MinerU 相关可视化配置（可在设置页中编辑）
    text_model = db.Column(db.String(100), nullable=True)  # 文本大模型名称（覆盖 Config.TEXT_MODEL）
    image_model = db.Column(db.String(100), nullable=True)  # 图片大模型名称（覆盖 Config.IMAGE_MODEL）
    mineru_api_base = db.Column(db.String(255), nullable=True)  # MinerU 服务地址（覆盖 Config.MINERU_API_BASE）
    mineru_token = db.Column(db.String(500), nullable=True)  # MinerU API Token（覆盖 Config.MINERU_TOKEN）
    image_caption_model = db.Column(db.String(100), nullable=True)  # 图片识别模型（覆盖 Config.IMAGE_CAPTION_MODEL）
    output_language = db.Column(db.String(10), nullable=False, default='zh')  # 输出语言偏好（zh, en, ja, auto）
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'ai_provider_format': self.ai_provider_format,
            'api_base_url': self.api_base_url,
            'api_key_length': len(self.api_key) if self.api_key else 0,
            'image_resolution': self.image_resolution,
            'image_aspect_ratio': self.image_aspect_ratio,
            'max_description_workers': self.max_description_workers,
            'max_image_workers': self.max_image_workers,
            'text_model': self.text_model,
            'image_model': self.image_model,
            'mineru_api_base': self.mineru_api_base,
            'mineru_token_length': len(self.mineru_token) if self.mineru_token else 0,
            'image_caption_model': self.image_caption_model,
            'output_language': self.output_language,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
        }

    @staticmethod
    def get_settings():
        """
        Get or create the single settings instance.

        - 首次创建时，用 Config（也就是 .env）里的值初始化，作为"系统默认值"
        - 之后所有读写都只走数据库，env 只影响初始化/重置逻辑
        - 强制使用 LiteLLM 作为提供商，gemini-3-pro-image 作为图像模型（不可通过页面修改）
        """
        settings = Settings.query.first()
        if not settings:
            # 延迟导入，避免循环依赖
            from config import Config

            # 强制使用 LiteLLM 配置，模型从 Config 读取
            settings = Settings(
                ai_provider_format='litellm',  # 硬编码为 litellm
                api_base_url=Config.LITELLM_BASE_URL,  # LiteLLM统一端点
                api_key=Config.LITELLM_API_KEY,
                image_resolution=Config.DEFAULT_RESOLUTION,
                image_aspect_ratio=Config.DEFAULT_ASPECT_RATIO,
                max_description_workers=Config.MAX_DESCRIPTION_WORKERS,
                max_image_workers=Config.MAX_IMAGE_WORKERS,
                text_model=Config.TEXT_MODEL,  # 从环境变量读取
                image_model=Config.IMAGE_MODEL,  # 从环境变量读取
                mineru_api_base=Config.MINERU_API_BASE,
                mineru_token=Config.MINERU_TOKEN,
                image_caption_model=Config.IMAGE_CAPTION_MODEL,  # 从环境变量读取
                output_language='zh',  # 默认中文
            )
            settings.id = 1
            db.session.add(settings)
            db.session.commit()

        # 确保现有记录也使用正确的配置（数据库迁移后的兼容性）
        from config import Config
        needs_update = False

        if settings.ai_provider_format != 'litellm':
            settings.ai_provider_format = 'litellm'
            settings.api_base_url = Config.LITELLM_BASE_URL
            settings.api_key = Config.LITELLM_API_KEY
            needs_update = True

        if settings.text_model != Config.TEXT_MODEL:
            settings.text_model = Config.TEXT_MODEL
            needs_update = True

        if settings.image_model != Config.IMAGE_MODEL:
            settings.image_model = Config.IMAGE_MODEL
            needs_update = True

        if settings.image_caption_model != Config.IMAGE_CAPTION_MODEL:
            settings.image_caption_model = Config.IMAGE_CAPTION_MODEL
            needs_update = True

        if needs_update:
            db.session.commit()

        return settings

    def __repr__(self):
        return f'<Settings id={self.id}>'
