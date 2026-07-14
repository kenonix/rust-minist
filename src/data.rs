use burn::data::dataloader::batcher::Batcher;
use burn::data::dataset::vision::MnistItem;
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};

/// ## MNIST 배치 데이터 구조체
///
/// 모델에 한 번에 입력으로 들어갈 이미지 배치와 타겟(정답 레이블) 배치를 묶어서 저장합니다.
/// 
/// ### 수학적 표현 및 텐서 크기(Shape)
/// - `images`: $X \in \mathbb{R}^{B \times 1 \times 28 \times 28}$
///   - $B$는 배치 크기(Batch Size), $1$은 채널 수(흑백), $28 \times 28$은 이미지 가로세로 크기입니다.
/// - `targets`: $Y \in \mathbb{Z}^{B}$
///   - 각 이미지에 대응되는 $0 \sim 9$ 사이의 정수형 클래스 레이블입니다.
#[derive(Clone, Debug)]
pub struct MnistBatch<B: Backend> {
    pub images: Tensor<B, 4>, // [BatchSize, 1, Height, Width]
    pub targets: Tensor<B, 1, Int>, // [BatchSize]
}

/// ## MNIST 데이터 배처(Batcher) 구조체
/// 
/// 데이터셋에서 개별 데이터(`MnistItem`)들을 모아 신경망 학습에 적합한 텐서 배치(`MnistBatch`)로 변환합니다.
#[derive(Clone)]
pub struct MnistBatcher<B: Backend> {
    device: B::Device,
}

impl<B: Backend> MnistBatcher<B> {
    /// 새로운 `MnistBatcher`를 생성하고 대상 연산 장치(CPU/GPU)를 설정합니다.
    pub fn new(device: B::Device) -> Self {
        Self { device }
    }
}

impl<B: Backend> Batcher<MnistItem, MnistBatch<B>> for MnistBatcher<B> {
    /// 개별 `MnistItem` 리스트를 하나의 `MnistBatch`로 병합 및 전처리합니다.
    ///
    /// ### 데이터 전처리 및 정규화 수식
    /// 1. **1차원 평탄화(Flatten)**:
    ///    개별 MNIST 이미지는 $28 \times 28$ 2차원 배열입니다. 이를 1차원 평탄화 데이터 $x \in \mathbb{R}^{784}$로 변환합니다.
    /// 
    /// 2. **정규화(Normalization)**:
    ///    픽셀의 본래 밝기값 $p_{i,j} \in [0, 255]$ 범위를 $[0.0, 1.0]$ 범위로 변환합니다.
    ///    $$x_{normalized} = \frac{p_{i,j}}{255.0}$$
    ///    *이유: 경사하강법(Gradient Descent) 시 가중치의 수렴 속도를 높이고 수치적 안정성을 확보하기 위함입니다.*
    /// 
    /// 3. **차원 재구성(Reshape)**:
    ///    2D Convolution 레이어의 입력 형식인 $[C, H, W]$ 채널 우선(Channel First) 구조로 변경합니다.
    ///    $$[28, 28] \xrightarrow{\text{reshape}} [1, 28, 28]$$ (흑백 채널 $C=1$ 추가)
    /// 
    /// 4. **배치 결합(Stack)**:
    ///    각각의 3차원 텐서들을 배치 차원(dim 0)으로 결합하여 4차원 텐서를 만듭니다.
    ///    $$X \in \mathbb{R}^{B \times 1 \times 28 \times 28}$$
    fn batch(&self, items: Vec<MnistItem>) -> MnistBatch<B> {
        // 1. 이미지 데이터 처리 및 정규화
        let images = items
            .iter()
            .map(|item| {
                // 2차원 배열 [[f32; 28]; 28]을 1차원 벡터로 평탄화
                let flat_image = item.image.iter().flatten().cloned().collect::<Vec<f32>>();
                
                // TensorData 생성: 1차원 벡터 데이터를 2차원 28x28 형상으로 지정
                TensorData::new(flat_image, [28, 28])
            })
            // TensorData로부터 지정된 장치(device)에 2차원 텐서 생성
            .map(|data| Tensor::<B, 2>::from_data(data, &self.device))
            // 2D CNN을 위해 채널 차원(1)을 맨 앞에 삽입하여 3차원 텐서 [1, 28, 28]로 형상 재구성
            .map(|tensor| tensor.reshape([1, 28, 28]))
            // 픽셀 값 정규화 [0, 255] -> [0.0, 1.0] (나눗셈 연산 수행)
            .map(|tensor| tensor.div_scalar(255.0))
            .collect::<Vec<_>>();

        // 2. 타겟(레이블) 데이터 처리
        let targets = items
            .iter()
            .map(|item| {
                // 각 정답 레이블(u8)을 i32 정수형 1차원 텐서 데이터로 변환
                TensorData::new(vec![item.label as i32], [1])
            })
            .map(|data| Tensor::<B, 1, Int>::from_data(data, &self.device))
            .collect::<Vec<_>>();

        // 3. 개별 텐서들을 하나의 큰 배치 텐서로 스택(Stack) 결합
        // Tensor::stack은 동일한 크기의 텐서 벡터들을 새로운 차원(여기서는 0번 차원)을 축으로 결합합니다.
        let images = Tensor::stack::<4>(images, 0); // 결과 크기: [BatchSize, 1, 28, 28]
        
        // 레이블들을 스택한 후 크기를 [BatchSize, 1]에서 [BatchSize]로 평탄화(Squeeze)합니다.
        let targets = Tensor::stack::<2>(targets, 0).squeeze::<1>(1); // 결과 크기: [BatchSize]

        MnistBatch { images, targets }
    }
}
