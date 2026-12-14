#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

@interface VCSyphonServer : NSObject

/// Dynamically loads Syphon.framework from the provided path and starts a SyphonMetalServer.
- (nullable instancetype)initWithName:(NSString *)name
                               device:(id<MTLDevice>)device
                        frameworkPath:(nullable NSString *)frameworkPath;

@property (nonatomic, readonly) BOOL hasClients;

- (void)publishTexture:(id<MTLTexture>)texture
       onCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
                 width:(NSUInteger)width
                height:(NSUInteger)height
               flipped:(BOOL)flipped;

- (void)stop;

@end

NS_ASSUME_NONNULL_END
