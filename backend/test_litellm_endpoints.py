#!/usr/bin/env python3
"""
LiteLLM API Endpoint 测试脚本
测试不同endpoint的可用性: /v1 和 /vertex_ai
"""
import base64
import json
from io import BytesIO
from openai import OpenAI
from PIL import Image
from google import genai
from google.genai import types

# 配置
API_KEY = "sk-zMOIJuxOCvddxjlu5jRLZw"
BASE_URL = "https://litellm-internal.123u.com/"
TEXT_MODEL = "gemini-3-pro"
IMAGE_MODEL = "gemini-3-pro-image"


def test_text_via_v1():
    """测试 1: 文本生成 via /v1 endpoint"""
    print("=" * 80)
    print("测试 1: 文本生成 (/v1 endpoint - OpenAI格式)")
    print("=" * 80)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    try:
        response = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=[
                {"role": "user", "content": "用中文说'你好世界'"}
            ],
            max_tokens=50
        )

        print("✓ API调用成功")
        print(f"模型: {TEXT_MODEL}")
        print(f"回复: {response.choices[0].message.content}")
        return True

    except Exception as e:
        print(f"✗ 失败: {type(e).__name__}: {e}")
        return False


def test_image_via_v1():
    """测试 2: 图像生成 via /v1 endpoint (OpenAI格式)"""
    print("\n" + "=" * 80)
    print("测试 2: 图像生成 (/v1 endpoint - OpenAI格式)")
    print("=" * 80)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    prompt = "Generate a simple red circle on white background"

    try:
        response = client.chat.completions.create(
            model=IMAGE_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        print("✓ API调用成功")
        message = response.choices[0].message

        print(f"\n===== Response 结构分析 =====")
        print(f"message.content type: {type(message.content)}")
        print(f"message.content value: {message.content[:500] if message.content else 'None'}")

        # 检查所有可能的字段
        print(f"\n===== 检查可能包含图像的字段 =====")
        for attr in ['content', 'image', 'data', 'file', 'image_url', 'file_id']:
            if hasattr(message, attr):
                val = getattr(message, attr)
                print(f"message.{attr}: {type(val)} - {str(val)[:100] if val else 'None'}")

        return response

    except Exception as e:
        print(f"✗ 失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_image_via_vertex_ai():
    """测试 3: 图像生成 via /vertex_ai endpoint (Vertex AI passthrough)"""
    print("\n" + "=" * 80)
    print("测试 3: 图像生成 (/vertex_ai endpoint - Vertex AI passthrough)")
    print("=" * 80)

    # Vertex AI endpoint
    vertex_base = "https://litellm-internal.123u.com/vertex_ai"

    try:
        # 使用 GenAI SDK 调用 Vertex AI passthrough
        http_options = types.HttpOptions(
            base_url=vertex_base,
            timeout=300000,  # 5分钟
            headers={'Authorization': f'Bearer {API_KEY}'}
        )

        client = genai.Client(
            http_options=http_options,
            api_key=API_KEY
        )

        prompt = "Generate a simple blue square on white background"

        print(f"调用模型: {IMAGE_MODEL}")
        print(f"Endpoint: {vertex_base}")

        response = client.models.generate_content(
            model=IMAGE_MODEL,
            contents=[prompt],
            config=types.GenerateContentConfig(
                response_modalities=['TEXT', 'IMAGE'],
                image_config=types.ImageConfig(
                    aspect_ratio='16:9',
                    image_size='2K'
                ),
            )
        )

        print("✓ API调用成功")

        print(f"\n===== Response 结构分析 =====")
        print(f"Response type: {type(response)}")
        print(f"Parts count: {len(response.parts) if hasattr(response, 'parts') else 'N/A'}")

        # 遍历所有parts
        for i, part in enumerate(response.parts):
            print(f"\n--- Part {i} ---")
            print(f"Type: {type(part)}")

            if part.text is not None:
                print(f"TEXT: {part.text[:200]}")
            else:
                print("TEXT: None")

            # 尝试提取图像
            try:
                image = part.as_image()
                if image:
                    print(f"IMAGE 成功提取!")
                    print(f"  Size: {image.size}")
                    print(f"  Mode: {image.mode}")

                    # 保存测试图像
                    output_path = "/tmp/test_vertex_ai_output.png"
                    image.save(output_path)
                    print(f"  已保存到: {output_path}")
                    return image
            except Exception as e:
                print(f"as_image() 失败: {e}")

        return response

    except Exception as e:
        print(f"✗ 失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_image_via_vertex_ai_with_reference():
    """测试 4: 图像生成 via /vertex_ai endpoint (带参考图像)"""
    print("\n" + "=" * 80)
    print("测试 4: 图像生成 (/vertex_ai endpoint - 带参考图像)")
    print("=" * 80)

    vertex_base = "https://litellm-internal.123u.com/vertex_ai"

    try:
        http_options = types.HttpOptions(
            base_url=vertex_base,
            timeout=300000,
            headers={'Authorization': f'Bearer {API_KEY}'}
        )

        client = genai.Client(
            http_options=http_options,
            api_key=API_KEY
        )

        # 创建测试参考图像
        ref_image = Image.new('RGB', (100, 100), color='green')

        prompt = "Generate a similar image but in red color"

        response = client.models.generate_content(
            model=IMAGE_MODEL,
            contents=[ref_image, prompt],
            config=types.GenerateContentConfig(
                response_modalities=['TEXT', 'IMAGE'],
                image_config=types.ImageConfig(
                    aspect_ratio='16:9',
                    image_size='2K'
                ),
            )
        )

        print("✓ API调用成功")

        # 遍历parts寻找图像
        for i, part in enumerate(response.parts):
            if part.text is None:
                try:
                    image = part.as_image()
                    if image:
                        print(f"✓ Part {i}: IMAGE found - {image.size}, {image.mode}")
                        output_path = "/tmp/test_vertex_ai_with_ref.png"
                        image.save(output_path)
                        print(f"  已保存到: {output_path}")
                        return image
                except Exception as e:
                    print(f"Part {i} 提取失败: {e}")

        return response

    except Exception as e:
        print(f"✗ 失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    print("\n" + "🧪 " * 20)
    print("LiteLLM Endpoint 测试")
    print("🧪 " * 20)
    print(f"\nBase URL: {BASE_URL}")
    print(f"Text Model: {TEXT_MODEL}")
    print(f"Image Model: {IMAGE_MODEL}\n")

    # 测试 1: 文本生成 via /v1
    text_ok = test_text_via_v1()

    if not text_ok:
        print("\n⚠️  文本生成失败，跳过图像测试")
        return

    # 测试 2: 图像生成 via /v1
    v1_response = test_image_via_v1()

    # 测试 3: 图像生成 via /vertex_ai
    vertex_response = test_image_via_vertex_ai()

    # 测试 4: 图像生成 via /vertex_ai (带参考图像)
    if vertex_response:
        test_image_via_vertex_ai_with_reference()

    # 总结
    print("\n" + "=" * 80)
    print("测试总结")
    print("=" * 80)
    print(f"1. 文本生成 (/v1): {'✓ 成功' if text_ok else '✗ 失败'}")
    print(f"2. 图像生成 (/v1): {'✓ 成功' if v1_response else '✗ 失败'}")
    print(f"3. 图像生成 (/vertex_ai): {'✓ 成功' if vertex_response else '✗ 失败'}")
    print("\n建议: 使用 " + ("✓ /vertex_ai endpoint" if vertex_response else "⚠️  需要进一步调试"))
    print("=" * 80)


if __name__ == "__main__":
    main()
