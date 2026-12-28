// opens a file from the visitor's computer and tells its length and size. nothing gets uploaded here
export function openVideo(file) {
  return new Promise((resolve, reject) => {
    const video = document.createElement('video')
    video.preload = 'metadata'
    video.onloadedmetadata = () => (Number.isFinite(video.duration) && video.videoWidth
      ? resolve({ src: video.src, seconds: video.duration, width: video.videoWidth, height: video.videoHeight })
      : reject(new Error('this browser cannot read the file')))
    video.onerror = () => reject(new Error('this browser cannot play the file'))
    video.src = URL.createObjectURL(file)
  })
}
