"""Review client: all models and image rendering live in the FastAPI process."""
import io
import json
import zipfile
from PIL import Image, ImageOps
import requests
import streamlit as st
from api_client import get, post

st.set_page_config(page_title='Pose Annotation Studio',layout='wide')
st.title('Pose Annotation Studio')
st.caption('CPU · COCO 17 · Nhãn sơ bộ cần kiểm duyệt')
with st.sidebar:
    st.header('Inference')
    mode = st.selectbox('Inference Mode',['maximum_quality','high_quality','standard'])
    detector = st.selectbox('Detector Model',['yolov8x'])
    pose = st.selectbox('Pose Model',['auto','vitpose_h','hrnet_w48'])
    detection = st.slider('Detection Confidence',0.01,1.0,0.15)
    keypoint = st.slider('Keypoint Confidence',0.0,1.0,0.3)
    padding = st.slider('Bounding Box Padding',0.0,1.0,0.25)
    tta = st.checkbox('Enable TTA',value=mode!='standard',key=f'tta_{mode}')
    fusion = st.checkbox('Enable Ensemble',value=mode=='maximum_quality',key=f'fusion_{mode}')
    threshold = st.slider('Fusion Threshold',0.0,0.5,0.05)
    strategy = st.selectbox('Fusion Strategy',['primary','mean_on_agreement'])
    resolution = st.select_slider('Detector Input Size',[640,960,1280,1600,1920,2560],value=1280)
    nms = st.slider('NMS Threshold',0.1,1.0,0.6)
    st.header('Visualization')
    boxes = st.checkbox('Show Bounding Boxes',True)
    skeleton = st.checkbox('Show Skeleton',True)
    names = st.checkbox('Show Keypoint Names')
    confidence = st.checkbox('Show Confidence')
    policy = st.selectbox('Export visibility policy',['provisional_visible','provisional_occluded','unlabeled'])
    st.caption('Visibility là chính sách xuất nhãn sơ bộ, không suy ra từ confidence.')
try:
    get('/health')
except requests.RequestException:
    st.warning('Backend chưa kết nối được. Chờ khởi động rồi tải lại trang.')

uploads = st.file_uploader('Upload ảnh hoặc ZIP dataset',type=['jpg','jpeg','png','webp','bmp','zip'],accept_multiple_files=True)
if st.button('Run Inference',type='primary',disabled=not uploads):
    options = dict(mode=mode,detector_model=detector,detection_confidence=detection,keypoint_confidence=keypoint,
                   bbox_padding=padding,tta=str(tta).lower(),fusion=str(fusion).lower(),fusion_threshold=threshold,
                   fusion_strategy=strategy,detector_resolution=resolution,nms_threshold=nms)
    if pose != 'auto': options['pose_model'] = pose
    try:
        with st.spinner('Đang chạy inference CPU. ViTPose-H có thể mất nhiều thời gian…'):
            # Streamlit owns uploaded buffers; requests sends them without loading models.
            for upload in uploads: upload.seek(0)
            response = post('/predict/batch',files=[('files',(u.name,u,'application/octet-stream')) for u in uploads],data=options)
            st.session_state['results'] = response.json()['results']
            st.session_state['source_uploads'] = list(uploads)
            st.session_state.pop('export_bundle',None)
    except (RuntimeError,requests.RequestException) as exc: st.error(str(exc))

def source_bytes(item):
    uploads = st.session_state.get('source_uploads', [])
    upload = uploads[item['source_index']]
    upload.seek(0)
    if item.get('member_index') is None:
        return upload.read()
    with zipfile.ZipFile(upload) as archive:
        member = archive.infolist()[item['member_index']]
        if member.file_size > 30*1024**2:
            raise ValueError('Image too large')
        return archive.read(member)

results = st.session_state.get('results',[])
if results:
    for item in results:
        if item.get('error'): st.error(f'{item["filename"]}: {item["error"]}')
    successful_items = [item for item in results if item.get('prediction')]
    successful = [item['prediction'] for item in successful_items]
    if successful:
        index = st.selectbox('Ảnh trong batch',range(len(successful)),format_func=lambda i:f'{i+1}. {successful[i]["filename"]}')
        prediction = successful[index]
        st.write(f'**{prediction["number_of_persons"]} người** · {prediction["inference_seconds"]:.2f} giây')
        try:
            original = source_bytes(successful_items[index])
            png = post('/visualize',files={'file':(prediction['filename'],original)},data=dict(
                prediction=json.dumps(prediction),boxes=str(boxes).lower(),skeleton=str(skeleton).lower(),
                names=str(names).lower(),confidence=str(confidence).lower())).content
            left,right = st.columns(2)
            left.image(ImageOps.exif_transpose(Image.open(io.BytesIO(original))),caption='Ảnh gốc',use_container_width=True)
            right.image(png,caption='Pose · màu đỏ: cần kiểm duyệt',use_container_width=True)
            st.download_button('Download annotated image',png,'annotated.png','image/png')
        except (RuntimeError,ValueError,requests.RequestException) as exc: st.error(str(exc))
        for i,person in enumerate(prediction['persons'],1):
            with st.expander(f'Person {i}'+(' · cần kiểm duyệt' if person['needs_review'] else '')):
                st.dataframe(person['keypoints'],use_container_width=True)
                st.json(person['raw_predictions'],expanded=False)
        st.download_button('Download prediction JSON',json.dumps(successful,indent=2),'predictions.json','application/json')
        if st.button('Prepare annotation downloads'):
            try:
                request = dict(predictions=successful,visibility_policy=policy)
                coco = post('/export/coco',json=request).content
                yolo = post('/export/yolo',json=request).content
                with zipfile.ZipFile(io.BytesIO(coco)) as archive: coco_json = archive.read('annotations.json')
                bundle = io.BytesIO()
                with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr('coco.zip',coco)
                    archive.writestr('yolo.zip',yolo)
                    for i,p in enumerate(successful,1):
                        data = source_bytes(successful_items[i-1])
                        visual = post('/visualize',files={'file':(p['filename'],data)},data={'prediction':json.dumps(p)}).content
                        archive.writestr(f'annotated/{i:06d}.png',visual)
                st.session_state['export_bundle'] = (policy,coco_json,coco,yolo,bundle.getvalue())
            except (RuntimeError,ValueError,requests.RequestException) as exc: st.error(str(exc))
        if 'export_bundle' in st.session_state and st.session_state['export_bundle'][0] == policy:
            _,coco_json,coco,yolo,bundle = st.session_state['export_bundle']
            for label,data,name,mime in [('COCO JSON',coco_json,'annotations.json','application/json'),
                ('COCO + metadata',coco,'coco.zip','application/zip'),('YOLO Pose labels',yolo,'yolo.zip','application/zip'),
                ('All results ZIP',bundle,'results.zip','application/zip')]:
                st.download_button(f'Download {label}',data,name,mime)
